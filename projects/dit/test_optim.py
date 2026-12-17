"""`--optimizer muon` on the tokenizer: which parameters Muon gets, that the two optimizers step together, and that `BatchedMuon` (the default `--muon-impl`) is torch.optim.Muon.

How `BatchedMuon` is checked against `torch.optim.Muon`, on identical gradients over several steps (the CPU tests below):
- Everything but the Newton-Schulz iteration (momentum, Nesterov, weight decay, the learning rate and its schedule, parameter groups, parameters without a gradient, state) with
  the iteration run in float32 in both: the parameters must agree to 1e-5 of the largest distance they moved (observed: they are identical).
- The whole thing in bf16, as in training: the iteration is torch's operations in torch's order, one `bmm` for the stack where torch does one `mm` per matrix, so the results are the
  same up to how a batched matmul sums. On the CPU this runs on they are bit-identical (largest error seen: printed at the end of the run). On another matmul library or a GPU they may differ in
  the last bf16 bits of an update element, and the iteration amplifies such noise: a bf16 iteration on a full-rank random matrix is up to 3% of its largest entry from the exact one
  (measured over shapes from 16x24 to 576x192), and 100% on a rank-deficient one. So the bf16 tests use full-rank gradients and allow 2^-4 of the largest distance a parameter moved,
  twice the noise of the iteration itself.
- The iteration alone, in float32, against a per-matrix reference: 1e-5."""

import copy
import io
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).parent))

from ae import TiTok, build_optimizer, muon_matrices  # noqa: E402
from config import AEConfig  # noqa: E402

from zoo.training import BatchedMuon, JointOptimizer, make_scheduler, muon_class  # noqa: E402
import zoo.training.optim as optim_module  # noqa: E402
from zoo.training.optim import newton_schulz_  # noqa: E402


def cfg(**kw) -> AEConfig:
    return AEConfig(width=64, depth=3, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=False, refine_width=16, weight_decay=0.01, lr=1e-3, **kw)


def names_of(net: TiTok, params) -> set[str]:
    ids = {id(p) for p in params}
    return {n for n, p in net.named_parameters() if id(p) in ids}


class MuonTests(unittest.TestCase):
    def test_adamw_is_the_default_and_a_plain_adamw(self):
        net = TiTok(cfg())
        self.assertIsInstance(build_optimizer(net, cfg()), torch.optim.AdamW)

    def test_muon_gets_only_the_2d_weights_of_the_blocks(self):
        net = TiTok(cfg(moe_experts=2))
        got = names_of(net, muon_matrices(net))
        self.assertTrue(got)
        for n in got:
            self.assertTrue(n.startswith(("encoder.blocks.", "decoder.blocks.")), n)
            self.assertNotIn(".mlp.gate.", n)
        for want in ("encoder.blocks.0.qkv.weight", "decoder.blocks.2.proj.weight", "encoder.blocks.0.mlp.0.weight", "encoder.blocks.2.mlp.shared.w1.weight"):  # attention, the dense first MLP, a shared expert
            self.assertIn(want, got)
        for left_out in ("encoder.patch_embed.weight", "encoder.proj.weight", "decoder.out.weight", "decoder.refine.0.weight", "decoder.blocks.1.mlp.gate.weight", "decoder.blocks.1.mlp.w1", "encoder.latents"):
            self.assertNotIn(left_out, got)

    def test_every_parameter_is_in_exactly_one_optimizer(self):
        for kw in ({}, {"moe_experts": 2}):
            net = TiTok(cfg(**kw))
            opt = build_optimizer(net, cfg(optimizer="muon", **kw))
            self.assertIsInstance(opt, JointOptimizer)
            seen = [id(p) for g in opt.param_groups for p in g["params"]]  # the sub-optimizers' groups, merged
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(set(seen), {id(p) for p in net.parameters() if p.requires_grad})

    def test_both_optimizers_step_and_the_scheduler_keeps_their_ratio(self):
        net = TiTok(cfg(moe_experts=2)).train()
        c = cfg(optimizer="muon", moe_experts=2, muon_lr=4e-3, lr_schedule="linear", warmup=2, moe_top_k=1)
        opt = build_optimizer(net, c)
        sched = make_scheduler(opt, c, 10)["scheduler"]
        muon = muon_matrices(net)
        before_muon, before_adam = muon[0].detach().clone(), net.encoder.patch_embed.weight.detach().clone()
        ratios = []
        for _ in range(4):
            out = net(torch.randn(2, 3, 64, 64))
            (out[0] if isinstance(out, tuple) else out).square().mean().backward()
            opt.step()
            opt.zero_grad()
            sched.step()
            lrs = [g["lr"] for g in opt.param_groups]
            ratios.append(max(lrs) / min(lrs))
        self.assertFalse(torch.equal(muon[0], before_muon))
        self.assertFalse(torch.equal(net.encoder.patch_embed.weight, before_adam))
        self.assertTrue(all(abs(r - 4.0) < 1e-6 for r in ratios), ratios)  # 4e-3 : 1e-3 all the way, through warmup and decay

    def test_partial_training_keeps_frozen_weights_out(self):
        net = TiTok(cfg())
        for p in net.encoder.parameters():
            p.requires_grad_(False)
        got = names_of(net, muon_matrices(net))
        self.assertTrue(got and all(n.startswith("decoder.") for n in got))


class OpCounter(TorchDispatchMode):
    """Counts the aten ops that do work (not the views): a stand-in for kernel launches, which need a GPU to count."""

    def __init__(self) -> None:
        super().__init__()
        self.ops: Counter = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not any(r.alias_info is not None and not r.alias_info.is_write for r in func._schema.returns):
            self.ops[func.overloadpacket.__name__] += 1
        return func(*args, **(kwargs or {}))


def aten_ops(optimizer: torch.optim.Optimizer) -> int:
    with OpCounter() as counter:
        optimizer.step()
    return sum(counter.ops.values())


SHAPES = [(24, 16), (16, 24), (16, 16), (24, 16), (16, 24), (8, 32), (32, 8), (16, 16), (24, 16)]  # tall, wide and square, with repeats (stacks of 3, 2 and 2)
BF16_TOL = 2**-4  # of the largest distance a parameter moved; see the module docstring


def make_params(shapes=SHAPES, dtype=torch.float32, seed=1) -> list[torch.nn.Parameter]:
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(*s, generator=g).to(dtype)) for s in shapes]


def set_grads(*param_lists, step: int, none=()) -> None:
    """The same random (full-rank) gradient on the parameters at the same index of every list; those whose index is in `none` get no gradient."""
    g = torch.Generator().manual_seed(100 + step)
    for i, ps in enumerate(zip(*param_lists)):
        grad = torch.randn(*ps[0].shape, generator=g)
        for p in ps:
            p.grad = None if i in none else grad.to(p.dtype)


def float32_newton_schulz(grad: torch.Tensor, ns_coefficients, ns_steps, eps) -> torch.Tensor:
    """torch.optim.Muon's `_zeropower_via_newtonschulz` with float32 in place of bfloat16."""
    a, b, c = ns_coefficients
    x = grad.to(dtype=torch.float32, copy=True)
    if grad.size(0) > grad.size(1):
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.T if grad.size(0) > grad.size(1) else x


def worst_error(case: unittest.TestCase, got: list[torch.Tensor], want: list[torch.Tensor], start: list[torch.Tensor], tol: float, slack: float = 0.0) -> float:
    """Each parameter of `got` against `want` (both started at `start`) within `tol` of the largest distance `want` moved, plus `slack` times the largest parameter (bf16 parameters round at every
    step). Returns the largest error as a fraction of the movement."""
    worst = 0.0
    for x, y, p0 in zip(got, want, start):
        x, y = x.detach().float(), y.detach().float()
        moved = (y - p0.float()).abs().max().item()
        err = (x - y).abs().max().item()
        case.assertLessEqual(err, tol * moved + slack * y.abs().max().item(), f"{tuple(x.shape)}: largest error {err:.2e}, largest movement {moved:.2e}")
        worst = max(worst, err / moved if moved else 0.0)
    return worst


class BatchedMuonTests(unittest.TestCase):
    max_error = 0.0  # the largest bf16 error seen by any test, as a fraction of the movement

    def run_pair(self, *, steps=4, shapes=SHAPES, dtype=torch.float32, none_at=None, lr_at=None, groups=None, tol=BF16_TOL, slack=0.0, **kw):
        """torch.optim.Muon and BatchedMuon from the same start on the same gradients, compared after every step. `none_at`: {step: indices of the parameters without a gradient};
        `lr_at`: {step: the lr every group is set to before it}; `groups`: parameter groups as dicts of indices and hyperparameters."""
        a, b = make_params(shapes, dtype), make_params(shapes, dtype)
        start = [p.detach().clone() for p in a]
        build = lambda ps: [{**g, "params": [ps[i] for i in g["params"]]} for g in groups] if groups else ps  # noqa: E731
        kw = {"lr": 0.02, "adjust_lr_fn": "match_rms_adamw", **kw}
        ref, opt = torch.optim.Muon(build(a), **kw), BatchedMuon(build(b), **kw)
        for step in range(steps):
            set_grads(a, b, step=step, none=(none_at or {}).get(step, ()))
            for o in (ref, opt):
                for g in o.param_groups:
                    if lr_at and step in lr_at:
                        g["lr"] = lr_at[step]
            ref.step()
            opt.step()
            err = worst_error(self, b, a, start, tol, slack)
            if tol == BF16_TOL and dtype == torch.float32:
                BatchedMuonTests.max_error = max(BatchedMuonTests.max_error, err)
        return a, b, start, ref, opt

    def run_pair_float32(self, **kw):
        """The same with the Newton-Schulz iteration in float32 on both sides, so that only the rest of the optimizer is compared."""
        with mock.patch.object(torch.optim._muon, "_zeropower_via_newtonschulz", float32_newton_schulz), mock.patch.object(optim_module, "_NS_DTYPE", torch.float32):
            return self.run_pair(tol=1e-5, **kw)

    CASES = [
        dict(),
        dict(nesterov=False, weight_decay=0.0),
        dict(adjust_lr_fn="original", weight_decay=0.05),
        dict(adjust_lr_fn="spectral_unclamped", momentum=0.9),
        dict(adjust_lr_fn=None, ns_steps=3),
        dict(ns_coefficients=(3.0, -3.2, 1.2), eps=1e-5),
        dict(weight_decay=0.0, momentum=0.0),
    ]

    def test_matches_torch_muon(self):
        for kw in self.CASES:
            with self.subTest(**kw):
                self.run_pair(**kw)

    def test_everything_but_the_iteration_matches_torch_muon_exactly(self):
        for kw in self.CASES:
            with self.subTest(**kw):
                self.run_pair_float32(**kw)

    def test_every_parameter_moves(self):
        _, b, start, _, _ = self.run_pair(steps=2)
        for p, p0 in zip(b, start):
            self.assertGreater((p.detach() - p0).abs().max().item(), 1e-3)

    def test_lr_changed_between_steps(self):
        self.run_pair_float32(steps=5, lr_at={1: 0.0, 2: 0.005, 4: 0.05})
        self.run_pair(steps=5, lr_at={1: 0.0, 2: 0.005, 4: 0.05})

    def test_a_lr_scheduler_reaches_it(self):
        ps = make_params()
        opt = BatchedMuon(ps, lr=0.02, adjust_lr_fn="match_rms_adamw")
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5**s)
        for step in range(3):
            set_grads(ps, step=step)
            opt.step()
            sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.02 * 0.5**3)

    def test_parameters_without_a_gradient_are_skipped(self):
        none_at = {1: (0, 3), 2: (3,), 3: (1,)}
        self.run_pair_float32(steps=4, none_at=none_at)
        self.run_pair(steps=4, none_at=none_at)
        ps = make_params()  # and a skipped parameter is not touched at all: no decay, no momentum, no state
        opt = BatchedMuon(ps, lr=0.02)
        set_grads(ps, step=0, none=(1,))
        opt.step()
        self.assertNotIn(ps[1], opt.state)
        self.assertEqual(len(opt.state), len(ps) - 1)
        before, buffer = [p.detach().clone() for p in ps], opt.state[ps[3]]["momentum_buffer"].clone()
        set_grads(ps, step=1, none=(3, 4))
        opt.step()
        self.assertTrue(torch.equal(ps[3], before[3]) and torch.equal(ps[4], before[4]) and torch.equal(opt.state[ps[3]]["momentum_buffer"], buffer))
        self.assertFalse(torch.equal(ps[0], before[0]))
        set_grads(ps, step=2, none=tuple(range(len(ps))))  # no gradients at all: a no-op
        opt.step()

    def test_a_zero_gradient_is_not_a_nan(self):
        a, b = make_params(), make_params()
        ref, opt = torch.optim.Muon(a, lr=0.02), BatchedMuon(b, lr=0.02)
        for step in range(2):
            set_grads(a, b, step=step)
            for i in (0, 4, 5):  # exactly zero, and so tiny the norm clamp (eps) decides
                for p in (a[i], b[i]):
                    p.grad = torch.zeros_like(p) if i == 0 else p.grad * 1e-12
            ref.step()
            opt.step()
        for x, y in zip(b, a):
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(torch.equal(x, y))

    def test_parameter_groups_have_their_own_hyperparameters(self):
        groups = [{"params": [0, 1, 2, 3], "lr": 0.02, "weight_decay": 0.1}, {"params": [4, 5, 6, 7, 8], "lr": 0.005, "weight_decay": 0.0, "momentum": 0.8, "nesterov": False}]
        self.run_pair_float32(steps=3, groups=groups, lr_at={2: 0.01})
        self.run_pair(steps=3, groups=groups, lr_at={2: 0.01})

    def test_bf16_parameters(self):
        self.run_pair_float32(steps=3, dtype=torch.bfloat16, slack=2**-7)  # the parameters round to bf16 at each step: allow a bf16 ulp
        self.run_pair(steps=3, dtype=torch.bfloat16, slack=2**-7)

    def test_newton_schulz_in_float32_is_the_per_matrix_iteration(self):
        g = torch.Generator().manual_seed(0)
        for shape in [(24, 16), (16, 24), (16, 16), (40, 7), (7, 40)]:
            stack = torch.randn(5, *shape, generator=g)
            got = newton_schulz_(stack.clone())
            want = torch.stack([float32_newton_schulz(m, (3.4445, -4.7750, 2.0315), 5, 1e-7) for m in stack])
            self.assertEqual(got.shape, stack.shape)  # the parameter's layout, whichever side the Gram matrix is on
            self.assertTrue(got.is_contiguous())
            self.assertLess((got - want).abs().max().item(), 1e-5, shape)

    def test_state_is_torchs_and_resumes(self):
        _, b, _, ref, opt = self.run_pair(steps=3)
        sd = opt.state_dict()
        self.assertEqual(set(sd["state"]), set(range(len(SHAPES))))
        for i, s in sd["state"].items():
            self.assertEqual(set(s), {"momentum_buffer"})  # per parameter, as torch's: nothing about the stacking
            self.assertEqual(s["momentum_buffer"].shape, SHAPES[i])
        self.assertEqual(sd["param_groups"][0]["params"], list(range(len(SHAPES))))
        buffer = io.BytesIO()
        torch.save(sd, buffer)  # what a Lightning checkpoint does
        buffer.seek(0)
        resumed = BatchedMuon([torch.nn.Parameter(p.detach().clone()) for p in b], lr=123.0, weight_decay=0.5)  # the hyperparameters come from the checkpoint
        resumed.load_state_dict(torch.load(buffer))
        self.assertEqual((resumed.param_groups[0]["lr"], resumed.param_groups[0]["weight_decay"]), (0.02, 0.1))
        theirs = resumed.param_groups[0]["params"]
        for step in range(3, 6):  # the run that never stopped and the resumed one agree exactly
            set_grads(b, theirs, step=step)
            opt.step()
            resumed.step()
        for p, q in zip(b, theirs):
            self.assertTrue(torch.equal(p, q))

    def test_checkpoints_are_interchangeable_with_torchs(self):
        a, b, _, ref, opt = self.run_pair(steps=2)
        kw = dict(lr=0.02, adjust_lr_fn="match_rms_adamw")
        into_batched = BatchedMuon([torch.nn.Parameter(p.detach().clone()) for p in a], **kw)  # torch's state, continued by BatchedMuon
        into_batched.load_state_dict(copy.deepcopy(ref.state_dict()))  # (a copy: load_state_dict keeps the tensors it is given)
        into_torch = torch.optim.Muon([torch.nn.Parameter(p.detach().clone()) for p in b], **kw)  # BatchedMuon's, continued by torch
        into_torch.load_state_dict(copy.deepcopy(opt.state_dict()))
        followers = [into_batched.param_groups[0]["params"], into_torch.param_groups[0]["params"]]
        start = [p.detach().clone() for p in a]
        for step in range(2, 4):
            set_grads(a, *followers, step=step)
            for o in (ref, into_batched, into_torch):
                o.step()
        for ps in followers:
            worst_error(self, ps, a, start, BF16_TOL)

    def test_it_launches_far_fewer_ops_than_torch(self):
        shapes = [(24, 16)] * 8 + [(16, 24)] * 4 + [(16, 16)] * 4  # 16 matrices, 3 shapes
        a, b = make_params(shapes), make_params(shapes)
        set_grads(a, b, step=0)
        ref, opt = torch.optim.Muon(a, lr=0.02), BatchedMuon(b, lr=0.02)
        ref.step()
        opt.step()  # the first step also allocates the momentum buffers
        set_grads(a, b, step=1)
        n_ref, n_opt = aten_ops(ref), aten_ops(opt)
        self.assertLess(n_opt * 4, n_ref, f"torch {n_ref} ops, batched {n_opt}")
        more = make_params(shapes * 3)  # three times the matrices, the same shapes: the same ops
        tripled = BatchedMuon(more, lr=0.02)
        set_grads(more, step=0)
        tripled.step()
        set_grads(more, step=1)
        self.assertEqual(aten_ops(tripled), n_opt)

    def test_bad_arguments(self):
        p = [torch.nn.Parameter(torch.randn(4, 4))]
        for kw in (dict(lr=-1.0), dict(momentum=-0.1), dict(weight_decay=-1.0), dict(adjust_lr_fn="nope"), dict(ns_steps=100), dict(ns_coefficients=(1.0, 2.0))):
            with self.assertRaises(ValueError, msg=str(kw)):
                BatchedMuon(p, **kw)
        for bad in (torch.randn(4), torch.randn(2, 3, 4)):  # Muon takes matrices
            with self.assertRaises(ValueError):
                BatchedMuon([torch.nn.Parameter(bad)])

    @classmethod
    def tearDownClass(cls) -> None:
        print(f"\nBatchedMuon against torch.optim.Muon in bf16: largest error {cls.max_error:.2e} of the largest movement (allowed {BF16_TOL:.2e})")


class MuonImplTests(unittest.TestCase):
    def test_muon_impl_picks_the_class(self):
        net = TiTok(cfg())
        self.assertEqual(AEConfig().muon_impl, "auto")
        self.assertIsInstance(build_optimizer(net, cfg(optimizer="muon")).optimizers[0], BatchedMuon)  # auto
        self.assertIsInstance(build_optimizer(net, cfg(optimizer="muon", muon_impl="batched")).optimizers[0], BatchedMuon)
        self.assertEqual(muon_class("auto"), (BatchedMuon, "batched"))
        self.assertEqual(muon_class("torch"), (torch.optim.Muon, "torch"))
        with self.assertRaises(ValueError):
            muon_class("fast")
        self.assertIsInstance(build_optimizer(net, cfg(optimizer="muon", muon_impl="torch")).optimizers[0], torch.optim.Muon)

    def test_both_impls_take_the_same_steps_on_the_tokenizer(self):
        torch.manual_seed(0)
        nets = [TiTok(cfg()).train() for _ in range(2)]
        nets[1].load_state_dict(nets[0].state_dict())
        start = [p.detach().clone() for p in muon_matrices(nets[0])]
        x = torch.randn(2, 3, 64, 64)
        opts = [build_optimizer(n, cfg(optimizer="muon", muon_impl=impl, muon_lr=4e-3)) for n, impl in zip(nets, ("torch", "batched"))]
        for n, o in zip(nets, opts):
            for _ in range(3):
                n(x).square().mean().backward()
                o.step()
                o.zero_grad()
        # a batch of 2 makes the gradients rank-deficient, where the bf16 iteration is all noise, so this checks the two are the same computation: identical here, a small multiple of a bf16 ulp elsewhere
        worst_error(self, muon_matrices(nets[1]), muon_matrices(nets[0]), start, 1e-4)
        for p, q in zip(nets[0].parameters(), nets[1].parameters()):  # the AdamW side is the same
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-4)

    def test_joint_optimizer_state_dict_resumes_a_checkpoint(self):
        for impl in ("batched", "torch"):
            with self.subTest(impl=impl):
                torch.manual_seed(0)
                net = TiTok(cfg()).train()
                c = cfg(optimizer="muon", muon_impl=impl, lr_schedule="linear", warmup=2)
                opt = build_optimizer(net, c)
                sched = make_scheduler(opt, c, 10)["scheduler"]
                x = torch.randn(2, 3, 64, 64)

                def step(n, o, s):
                    n(x).square().mean().backward()
                    o.step()
                    o.zero_grad()
                    s.step()

                for _ in range(3):
                    step(net, opt, sched)
                buffer = io.BytesIO()
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, buffer)
                buffer.seek(0)
                ckpt = torch.load(buffer)
                net2 = TiTok(cfg()).train()
                net2.load_state_dict(ckpt["net"])
                opt2 = build_optimizer(net2, c)
                sched2 = make_scheduler(opt2, c, 10)["scheduler"]
                opt2.load_state_dict(ckpt["opt"])
                sched2.load_state_dict(ckpt["sched"])
                for _ in range(3):
                    step(net, opt, sched)
                    step(net2, opt2, sched2)
                for p, q in zip(net.parameters(), net2.parameters()):
                    self.assertTrue(torch.equal(p, q))
                self.assertEqual([g["lr"] for g in opt.param_groups], [g["lr"] for g in opt2.param_groups])


if __name__ == "__main__":
    unittest.main()
