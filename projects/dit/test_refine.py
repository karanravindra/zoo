"""Tests of the spatial decoder head and refine kernels. Run: `uv run --group dit python -m unittest projects/dit/test_refine.py -v`
(from the repo root; the kernel tests need CUDA and are skipped without it, e.g. with `CUDA_VISIBLE_DEVICES=`)."""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from ae import LitAE, TiTok, refined, spatial_head  # noqa: E402
from config import AEConfig  # noqa: E402

CUDA = torch.cuda.is_available()


def make_head(width: int, layers: int = 3) -> nn.Sequential:
    """The decoder's head, with every layer non-zero (the real one starts as the identity, which would test little)."""
    modules: list[nn.Module] = [nn.Conv2d(3, width, 3, padding=1), nn.SiLU()]
    for _ in range(layers - 2):
        modules += [nn.Conv2d(width, width, 3, padding=1), nn.SiLU()]
    modules.append(nn.Conv2d(width, 3, 3, padding=1))
    head = nn.Sequential(*modules)
    for m in head:
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, std=0.15)
            nn.init.normal_(m.bias, std=0.1)
    return head


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


class SpatialHeadTests(unittest.TestCase):
    def test_neighboring_patch_features_affect_the_output(self):
        head = spatial_head(1, 1, 4)
        for conv in head.modules():
            if isinstance(conv, nn.Conv2d):
                nn.init.ones_(conv.weight)
                nn.init.zeros_(conv.bias)
        patches = torch.ones(1, 1, 2, 2, requires_grad=True)
        head(patches)[0, 0, 1, 3].backward()  # pixel in the top-left patch, near the patch boundary
        self.assertGreater(patches.grad[0, 0, 0, 1].item(), 0)

    def test_spatial_head_trains_in_decoder_head_mode(self):
        c = AEConfig(width=32, depth=1, heads=4, patch_size=6, num_tokens=4, latent_dim=4, pos_grid=4, train=["decoder-head"])
        module = LitAE(asdict(c))
        x = torch.randn(2, 3, 24, 30)
        z = module.encode(x)
        self.assertEqual(z.shape, (2, 4, 4))
        recon = module.decode(z, x.shape[-2:])
        self.assertEqual(recon.shape, x.shape)
        recon.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in module.net.decoder.out.parameters()))
        self.assertTrue(all(not p.requires_grad for p in module.net.encoder.parameters()))

    def test_saved_configs_rebuild_both_heads(self):
        for width in (0, AEConfig.spatial_width):
            with self.subTest(width=width):
                c = AEConfig(width=32, depth=1, heads=4, num_tokens=4, latent_dim=4, pos_grid=4, spatial_width=width)
                net = TiTok(c)
                saved = asdict(c)
                if width == 0:
                    del saved["spatial_width"]  # config from an older checkpoint
                module = LitAE(saved)
                module.net.load_state_dict(net.state_dict())
                x = torch.randn(1, 3, 32, 48)
                torch.testing.assert_close(module.net(x), net(x))


class RefineTests(unittest.TestCase):
    def test_cpu_and_fp32_take_the_layers(self):
        head = make_head(16)
        img = torch.randn(2, 3, 16, 16)
        torch.testing.assert_close(refined(img, head, "auto", True), img + head(img))
        torch.testing.assert_close(refined(img, head, "cudnn", True), img + head(img))
        torch.testing.assert_close(refined(img, head, "triton", False), img + head(img))  # scoring and sampling fall back
        with self.assertRaises(ValueError):
            refined(img, head, "triton", True)  # training with the kernels forced, where they cannot run

    def test_checkpoints_are_the_same_under_every_implementation(self):
        """The same parameters under every implementation: a checkpoint loads into either."""
        kw = dict(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, refine_width=16, compile=False)
        keys = {impl: list(TiTok(AEConfig(**kw, refine_impl=impl)).state_dict()) for impl in ("auto", "triton", "cudnn")}
        self.assertEqual(keys["auto"], keys["triton"])
        self.assertEqual(keys["auto"], keys["cudnn"])

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_matches_an_fp32_reference(self):
        """Output and every gradient (the image's, each weight's, each bias') against the layers in fp32, at odd sizes (the border masks), within what cuDNN's own bf16 path gets."""
        import refine

        torch.manual_seed(0)
        for width, layers, (b, h, w) in ((16, 3, (2, 37, 53)), (32, 3, (3, 40, 64)), (16, 4, (2, 33, 35)), (64, 2, (1, 20, 21))):
            head = make_head(width, layers).cuda()
            img = torch.randn(b, 3, h, w, device="cuda").clamp(-2, 2)
            weight = torch.randn(b, 3, h, w, device="cuda")
            x32 = img.clone().requires_grad_()
            ref = x32 + head(x32)
            (ref * weight).sum().backward()
            ref_grads = [p.grad.clone() for p in head.parameters()]
            head.zero_grad()
            xb = img.bfloat16().requires_grad_()
            out = refine.refine_triton(xb, head)
            (out.float() * weight).sum().backward()
            with self.subTest(width=width, layers=layers):
                self.assertLess(rel(out, ref), 1e-2)
                self.assertLess(rel(xb.grad, x32.grad), 1.2e-2)
                for p, g in zip(head.parameters(), ref_grads):
                    self.assertLess(rel(p.grad, g), 2e-2)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_frozen_head_gets_no_weight_gradients(self):
        import refine

        head = make_head(16).cuda().requires_grad_(False)
        xb = torch.randn(2, 3, 24, 24, device="cuda").bfloat16().requires_grad_()
        refine.refine_triton(xb, head).float().sum().backward()
        self.assertTrue(all(p.grad is None for p in head.parameters()))
        self.assertIsNotNone(xb.grad)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_compiled_matches_eager(self):
        """The ops are opaque to torch.compile: the compiled forward and backward agree with the eager ones."""
        import refine

        torch.manual_seed(0)
        head = make_head(16).cuda()
        img = torch.randn(2, 3, 32, 48, device="cuda").bfloat16()
        weight = torch.randn(2, 3, 32, 48, device="cuda")
        results = []
        for fn in (lambda x: refine.refine_triton(x, head), torch.compile(lambda x: refine.refine_triton(x, head), dynamic=False)):
            head.zero_grad()
            x = img.clone().requires_grad_()
            out = fn(x)
            (out.float() * weight).sum().backward()
            results.append((out.detach(), x.grad, [p.grad.clone() for p in head.parameters()]))
        (o1, dx1, g1), (o2, dx2, g2) = results
        self.assertLess(rel(o2, o1), 1e-3)
        self.assertLess(rel(dx2, dx1), 1e-3)
        for a, b in zip(g2, g1):
            self.assertLess(rel(a, b), 1e-3)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_the_tokenizer_agrees_across_implementations(self):
        """The same weights give the same reconstruction and the same loss under the kernels and cuDNN, in bf16 autocast, through the whole tokenizer."""
        torch.manual_seed(0)
        kw = dict(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, refine_width=16, compile=False)
        a = TiTok(AEConfig(**kw, refine_impl="triton")).cuda().train()
        b = TiTok(AEConfig(**kw, refine_impl="cudnn")).cuda().train()
        for m in a.decoder.refine:  # the last convolution starts at zero (the identity): make the head do something
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.1)
        b.load_state_dict(a.state_dict())
        x = torch.randn(2, 3, 64, 64, device="cuda").clamp(-1, 1)
        outs = []
        for net in (a, b):
            net.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                recon = net(x)
            recon.float().pow(2).mean().backward()
            outs.append((recon.detach(), [p.grad.clone() for p in net.decoder.refine.parameters()]))
        self.assertLess(rel(outs[0][0], outs[1][0]), 2e-2)
        for ga, gb in zip(outs[0][1], outs[1][1]):
            self.assertLess(rel(ga, gb), 5e-2)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_a_lightning_step_runs_with_the_kernels(self):
        """`LitAE.training_step` with the kernels, compile off, in bf16 autocast, ends in a finite loss and gradients on the head."""
        cfg = AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, refine_width=16, compile=False, lpips_net="none", edge_weight=1.0)
        module = LitAE(asdict(cfg)).cuda().train()
        for m in module.net.decoder.refine:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.1)
        x = torch.randn(2, 3, 64, 64, device="cuda").clamp(-1, 1)
        with torch.autocast("cuda", torch.bfloat16):
            recon = module.net(x)
        loss = (recon.float() - x).abs().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.net.decoder.refine.parameters()))


if __name__ == "__main__":
    unittest.main()
