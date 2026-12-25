"""`--optimizer muon` on the tokenizer: which parameters Muon gets, that the two optimizers step together, and that both `--muon-impl`s take the same steps. `tests/test_muon.py` checks `BatchedMuon` itself
against torch.optim.Muon."""

import io
import unittest

import torch

from ae import TiTok
from config import AEConfig
from optim.tokenizer import build_optimizer, muon_matrices

from zoo.training import BatchedMuon, JointOptimizer, make_scheduler, muon_class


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
