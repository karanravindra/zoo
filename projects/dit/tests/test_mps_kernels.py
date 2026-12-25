"""Parity checks for the tokenizer's eager Metal kernels (`kernels/titok.py`)."""

import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from ae import TiTok
from config import AEConfig
from kernels import titok as metal
from layers.bottleneck import Bottleneck
from layers.position import apply_rope, rope_table
from optim.tokenizer import build_optimizer

from zoo.kernels.mps import APPLE_SILICON, MetalMuon
from zoo.nn.mlp import SwiGLU


@unittest.skipUnless(APPLE_SILICON and torch.backends.mps.is_available(), "requires Apple Silicon")
class MetalKernelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def compare(self, reference, actual, inputs, params, tol=0.01):
        """Different FP32 accumulation orders can move BF16 rounding across a boundary."""
        with torch.autocast("mps", torch.bfloat16):
            expected, got = reference(*inputs), actual(*inputs)
        self.assertEqual(expected.shape, got.shape)
        self.assertEqual(expected.dtype, got.dtype)
        xs = (*inputs, *params)
        g = torch.randn_like(expected)
        ref = torch.autograd.grad(expected, xs, g)
        new = torch.autograd.grad(got, xs, g)
        for i, (x, y) in enumerate(zip((expected, *ref), (got, *new))):
            error = (x.float() - y.float()).norm() / x.float().norm().clamp_min(1e-6)
            self.assertLess(error.item(), tol, f"output/gradient {i}: {x.shape}")

    def test_residual_and_normalization_gradients(self):
        layer = nn.RMSNorm(128, eps=1e-6, device="mps")
        with torch.no_grad():
            layer.weight.uniform_(-1, 1)
        x = torch.randn(3, 2, 128, device="mps").transpose(0, 1).requires_grad_()
        b = torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True)
        self.compare(layer, lambda x: metal.norm(x, layer)[1], (x,), layer.parameters(), 1e-5)
        self.compare(lambda x, b: torch.stack([x+b, layer(x+b)]), lambda x, b: torch.stack(metal.norm(x, layer, b)),
                     (x, b), layer.parameters())

    def test_gate_keeps_separate_parameter_gradients(self):
        layer = SwiGLU(128, 256).to("mps")
        x = torch.randn(2, 17, 128, device="mps", requires_grad=True)
        self.compare(layer, lambda x: metal.swiglu(x, layer), (x,), layer.parameters())

    def test_rotary_with_packed_keys_and_unrotated_latents(self):
        rope = rope_table(64, 4, 5, 7, torch.device("mps"))
        kv = torch.randn(2, 27, 2, 3, 64, device="mps", dtype=torch.bfloat16)
        k = kv[:, :, 1].transpose(1, 2).requires_grad_()
        self.compare(lambda x: apply_rope(x, *rope), lambda x: metal.rotate(x, *rope), (k,), (), 1e-6)

    def test_fsq_codes_and_straight_through_gradient(self):
        levels = (8, 8, 8, 5, 5, 5)
        z = torch.randn(4, 128, 6, device="mps", dtype=torch.bfloat16, requires_grad=True)
        self.compare(Bottleneck("fsq", levels).to("mps"), Bottleneck("fsq", levels, "auto").to("mps"), (z,), (), 1e-6)

    def test_l1_channel_layout_and_zero_residual(self):
        x = torch.randn(2, 4, 16, 3, device="mps", dtype=torch.bfloat16).permute(0, 3, 1, 2).requires_grad_()
        target = torch.randn(x.shape, device="mps")
        target[:, 1] = x.detach()[:, 1]
        self.compare(lambda y: F.l1_loss(y.float(), target), lambda y: metal.l1(y, target), (x,), (), 1e-6)

    def test_spatial_and_refine(self):
        # Rectangular, multiple images, nonzero final weights: exercise padding,
        # phase order, the residual path and every convolution's weight gradient.
        cfg = AEConfig(width=32, heads=2, depth=2, num_tokens=8, patch_size=4, refine_width=16)
        dec = TiTok(cfg).decoder.to("mps")
        with torch.no_grad():
            dec.refine[-1].weight.normal_(std=0.05)
        grid = torch.randn(2, 32, 5, 16, device="mps", requires_grad=True)
        img = torch.randn(2, 3, 20, 64, dtype=torch.bfloat16, device="mps", requires_grad=True)
        for mode in ("auto", "fused"):
            with self.subTest(mode=mode):
                self.compare(dec.out, lambda x, mode=mode: metal.spatial(x, dec.out, mode), (grid,), dec.out.parameters(), 0.025)
                self.compare(lambda x: x + dec.refine(x), lambda x, mode=mode: metal.refine(x, dec.refine, mode),
                             (img,), dec.refine.parameters(), 0.025)

    def test_unsupported_tiles_and_frozen_weights(self):
        cfg = AEConfig(width=32, heads=2, depth=2, num_tokens=8, patch_size=6, spatial_width=32, refine_width=16)
        dec = TiTok(cfg).decoder.to("mps").requires_grad_(False)
        grid = torch.randn(1, 32, 5, 7, device="mps", requires_grad=True)
        self.compare(dec.out, lambda x: metal.spatial(x, dec.out, "fused"), (grid,), ())
        img = torch.randn(1, 3, 10, 32, dtype=torch.bfloat16, device="mps", requires_grad=True)
        self.compare(lambda x: x + dec.refine(x), lambda x: metal.refine(x, dec.refine, "fused"), (img,), ())

    def test_checkpoint_compatibility_and_dispatch(self):
        cfg = AEConfig(width=128, heads=2, depth=3, num_reads=2, num_tokens=8, rope=True, rmsnorm=True,
                       swiglu=True, patch_size=4, pos_grid=8, refine_width=16, optimizer="muon", compile=False)
        fast = replace(cfg, mps_kernels="fused")
        net = TiTok(fast).to("mps")
        net.load_state_dict(TiTok(cfg).state_dict(), strict=True)
        self.assertIsInstance(build_optimizer(net, fast).optimizers[0], MetalMuon)
        with torch.autocast("mps", torch.bfloat16):
            out = net(torch.randn(2, 3, 32, 32, device="mps"))
        grads = torch.autograd.grad(out.float().square().mean(), tuple(net.parameters()))
        self.assertTrue(all(t.isfinite().all().item() for t in grads))
