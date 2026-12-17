"""Tests of the autoencoder's mixture of experts. Run: `uv run --group dit python -m unittest projects/dit/test_moe.py -v`
(from the repo root; `CUDA_VISIBLE_DEVICES=` hides the GPU, so the CUDA test is skipped, e.g. while a run is using it)."""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from ae import LitAE, MoE, TiTok, edge_loss, param_groups  # noqa: E402
from config import AEConfig  # noqa: E402


def reference_routed_mlp(x, order, back, weight, offs, w1, w3, w2, top_k, out_dtype):
    """`zoo.gmm.routed_mlp` in plain torch: rows sorted by expert (`order`), `offs` the end row of each expert, the weighted combine through `back`."""
    rows = x[order // top_k]
    out = torch.empty_like(rows)
    start = 0
    for e, end in enumerate(offs.tolist()):
        r = rows[start:end]
        out[start:end] = F.linear(F.silu(F.linear(r, w1[e])) * F.linear(r, w3[e]), w2[e])
        start = end
    return (out[back].view(-1, top_k, x.shape[1]).float() * weight.view(-1, top_k, 1)).sum(1).to(out_dtype)


class MoETests(unittest.TestCase):
    def test_kernel_glue_matches_the_masked_path(self):
        """The sorted order, its inverse and the offsets handed to the kernel give the same layer as evaluating every expert and masking."""
        torch.manual_seed(0)
        for experts, top_k in ((2, 1), (4, 2)):
            m = MoE(32, 64, experts=experts, shared=1, top_k=top_k, routing="token", impl="dense")
            x = torch.randn(3, 7, 32)
            want = m(x)
            saved = (MoE.routed, MoE.uses_triton)
            try:
                MoE.routed, MoE.uses_triton = staticmethod(reference_routed_mlp), lambda self, x: True
                got = m(x)
            finally:
                MoE.routed, MoE.uses_triton = saved
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    def test_triton_refuses_cpu(self):
        m = MoE(32, 64, experts=2, shared=1, top_k=1, routing="token", impl="dense")
        m.impl = "triton"
        with self.assertRaises(ValueError):
            m(torch.randn(1, 4, 32))

    def test_triton_in_eval_falls_back(self):
        """A forced `triton` only raises in training: scoring and sampling run in fp32, anywhere."""
        torch.manual_seed(0)
        m = MoE(32, 64, experts=2, shared=1, top_k=1, routing="token", impl="dense")
        x = torch.randn(1, 4, 32)
        want = m.eval()(x)
        m.impl = "triton"
        torch.testing.assert_close(m.eval()(x), want)

    def test_auto_is_dense_on_cpu(self):
        m = MoE(32, 64, experts=2, shared=1, top_k=1, routing="token", impl="auto")
        self.assertFalse(m.uses_triton(torch.randn(1, 4, 32)))

    def test_expert_choice_ignores_impl(self):
        m = MoE(32, 64, experts=2, shared=1, top_k=1, routing="expert", impl="triton")
        self.assertEqual(m(torch.randn(1, 6, 32)).shape, (1, 6, 32))

    def test_model_builds_and_backpropagates(self):
        c = AEConfig(width=64, depth=3, heads=4, patch_size=16, num_tokens=8, latent_dim=4, mlp_ratio=4.0, pos_grid=4, compile=False, moe_experts=2)
        n = TiTok(c)
        out, balance, imbalance = n(torch.randn(2, 3, 64, 64).clamp(-1, 1), moe_stats=True)
        (out.sum() + balance).backward()
        self.assertTrue(all(p.grad is not None for k, p in n.named_parameters() if "pos" not in k))

    def test_expert_choice_matches_a_per_expert_loop(self):
        """Each expert takes its n * top_k / experts best-scoring tokens of each sequence; checked against a loop that does exactly that."""
        torch.manual_seed(0)
        for experts, top_k, n in ((2, 1, 6), (3, 2, 6)):
            m = MoE(32, 64, experts=experts, shared=0, top_k=top_k, routing="expert", impl="dense")
            x = torch.randn(2, n, 32)
            scores = m.gate(x).softmax(-1)
            c = max(1, round(n * top_k / experts))
            want = torch.zeros_like(x)
            for b in range(2):
                for e in range(experts):
                    for i in scores[b, :, e].topk(c).indices:
                        want[b, i] += (F.silu(m.w1[e] @ x[b, i]) * (m.w3[e] @ x[b, i])) @ m.w2[e].T * scores[b, i, e]
            torch.testing.assert_close(m(x), want, atol=1e-5, rtol=1e-5)

    def test_matrices_decay_and_embeddings_do_not(self):
        c = AEConfig(width=64, depth=3, heads=4, patch_size=16, num_tokens=8, latent_dim=4, mlp_ratio=4.0, pos_grid=4, compile=False, moe_experts=2)
        n = TiTok(c)
        names = {id(p): k for k, p in n.named_parameters()}
        decay, plain = (({names[id(p)] for p in g["params"]}) for g in param_groups(n, 0.01))
        self.assertTrue(all(k in decay for k in names.values() if k.endswith((".mlp.w1", ".mlp.w3", ".mlp.w2"))))
        self.assertFalse(any("pos" in k or "latents" in k or "mask" in k for k in decay))
        self.assertEqual(len(decay) + len(plain), len(names))

    def test_compiled_training_losses_match_eager_and_stay_out_of_the_checkpoint(self):
        """With `compile` the training step's LPIPS and edge losses are compiled wrappers: same values, and not part of the state dict."""
        try:
            module = LitAE(asdict(AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=True, lpips_net="alex")))
            module.lpips()
        except Exception as e:  # the torchvision weights are not cached and there is no network
            self.skipTest(f"cannot build LPIPS: {type(e).__name__}")
        lpips_fn, edge_fn = module.train_loss_fns()
        a, b = torch.randn(2, 3, 64, 64).clamp(-1, 1), torch.randn(2, 3, 64, 64).clamp(-1, 1)
        torch.testing.assert_close(lpips_fn(a, b), module.lpips()(a, b), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(edge_fn(a, b), edge_loss(a, b), atol=1e-5, rtol=1e-5)
        self.assertFalse(any("_orig_mod" in k or "lpips" in k.lower() for k in module.state_dict()))
        eager = LitAE(asdict(AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=False, lpips_net="alex"))).train_loss_fns()
        self.assertIs(eager[1], edge_loss)  # without compile: the eager function itself

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_triton_matches_dense(self):
        """On the GPU, in bf16 autocast: the Triton layer and the masked one agree in the output and in every gradient."""
        torch.manual_seed(0)
        m = MoE(384, 512, experts=2, shared=1, top_k=1, routing="token", impl="triton").cuda()
        x = torch.randn(4, 384, 384, device="cuda", requires_grad=True)
        outs = {}
        for impl in ("triton", "dense"):
            m.impl = impl
            m.zero_grad(set_to_none=True)
            x.grad = None
            with torch.autocast("cuda", torch.bfloat16):
                y = m(x)
            y.float().square().mean().backward()
            outs[impl] = (y.float(), x.grad.clone(), m.w1.grad.clone(), m.w2.grad.clone(), m.gate.weight.grad.clone())
        for a, b in zip(outs["triton"], outs["dense"]):
            self.assertLess(((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item(), 0.05)


if __name__ == "__main__":
    unittest.main()
