"""The frequency-domain losses (`--fft-weight`, `--fft-mode`) and the `hf_power` metric."""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

from ae import FREQ_LOSSES, LitAE, hf_power, radial_frequency  # noqa: E402
from config import AEConfig  # noqa: E402


def images(n: int = 4, size: int = 64) -> torch.Tensor:
    """Smooth structure plus fine texture, in [-1, 1]."""
    torch.manual_seed(0)
    coarse = F.interpolate(torch.randn(n, 3, size // 8, size // 8), size=size, mode="bilinear", align_corners=False)
    return (coarse + 0.3 * torch.randn(n, 3, size, size)).clamp(-1, 1)


def blur(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(F.avg_pool2d(x, 4), scale_factor=4, mode="bilinear", align_corners=False)


class FrequencyLossTests(unittest.TestCase):
    def test_identical_images_cost_nothing(self):
        x = images()
        for name, fn in FREQ_LOSSES.items():
            self.assertAlmostEqual(fn(x, x.clone()).item(), 0.0, places=6, msg=name)

    def test_blurring_costs_more_than_a_hair_of_noise(self):
        x = images()
        near = x + 0.01 * torch.randn_like(x)
        for name, fn in FREQ_LOSSES.items():
            self.assertGreater(fn(blur(x), x).item(), 3 * fn(near, x).item(), name)

    def test_laplacian_counts_fine_detail_more_than_coarse_structure(self):
        """The same mean absolute error as a fine checkerboard and as a coarse sine wave (a period of 32 px, not aligned with the pooling blocks, which a square wave would be and so be invisible to the pyramid):
        the loss charges the fine one more (its finest band weighs 8, the coarsest 1). With the weights the other way round the ratio is 0.4."""
        x = torch.zeros(2, 3, 64, 64)
        fine = 0.2 * ((torch.arange(64)[:, None] + torch.arange(64)[None, :]) % 2 * 2 - 1).float().expand(2, 3, 64, 64)
        coarse = torch.sin(2 * torch.pi * (torch.arange(64).float()[None, :] + 0.3) / 32).expand(2, 3, 64, 64)
        coarse = coarse * (fine.abs().mean() / coarse.abs().mean())
        self.assertGreater(FREQ_LOSSES["lap"](x + fine, x).item(), 2 * FREQ_LOSSES["lap"](x + coarse, x).item())

    def test_windowed_amplitude_cannot_be_satisfied_by_one_fixed_burst_of_noise(self):
        """What `amp` did at weight 7: a fixed speckle blob at one patch of every image. (This stops that one blob, not a lattice of them, one per window: `wamp` grew those, see the README.) A textured target and a smooth reconstruction plus one 16 px burst of noise: the global loss drops by about 11% for it (a big
        reward for a few pixels), the windowed one by under 2%. Texture in the wrong half of the image gets partial credit from the global loss and is punished by the windowed one."""
        torch.manual_seed(0)
        size = 256
        tex, smooth = 0.3 * torch.randn(2, 3, size, size), torch.zeros(2, 3, size, size)
        burst = torch.zeros_like(tex)
        burst[..., 112:128, 144:160] = 0.5 * torch.randn(1, 3, 16, 16)
        gain = {k: 1 - FREQ_LOSSES[k](burst, tex).item() / FREQ_LOSSES[k](smooth, tex).item() for k in ("amp", "wamp")}
        self.assertGreater(gain["amp"], 0.05)
        self.assertLess(gain["wamp"], 0.02)
        left, moved = torch.zeros_like(tex), torch.zeros_like(tex)
        left[..., : size // 2] = tex[..., : size // 2]
        moved[..., size // 2 :] = tex[..., size // 2 :]
        for k, wrong_place_vs_nothing in (("amp", lambda r: r < 1.0), ("wamp", lambda r: r > 1.0)):
            ratio = FREQ_LOSSES[k](moved, left).item() / FREQ_LOSSES[k](smooth, left).item()
            self.assertTrue(wrong_place_vs_nothing(ratio), (k, ratio))

    def test_gradient_reaches_the_reconstruction_only_and_is_finite(self):
        x = images()
        for name, fn in FREQ_LOSSES.items():
            rec = blur(x).clone().requires_grad_()
            target = x.clone().requires_grad_()
            fn(rec, target.detach()).backward()
            self.assertTrue(torch.isfinite(rec.grad).all() and rec.grad.abs().sum() > 0, name)

    def test_runs_in_float32_under_autocast(self):
        x = images()
        with torch.autocast("cpu", torch.bfloat16):
            for name, fn in FREQ_LOSSES.items():
                self.assertEqual(fn(blur(x).bfloat16(), x).dtype, torch.float32, name)

    def test_compiled_matches_eager(self):
        x, rec = images(2, 32), blur(images(2, 32))
        for name, fn in FREQ_LOSSES.items():
            torch.testing.assert_close(torch.compile(fn, dynamic=False)(rec, x), fn(rec, x), atol=1e-5, rtol=1e-4, msg=name)

    def test_radial_frequency_reaches_the_nyquist_frequency(self):
        r = radial_frequency(8, 8, "cpu")
        self.assertEqual(r.shape, (8, 5))
        self.assertEqual(r[0, 0].item(), 0.0)
        self.assertAlmostEqual(r[0, -1].item(), 0.5)
        self.assertAlmostEqual(r[4, 4].item(), 0.5 * 2**0.5)


class HFPowerTests(unittest.TestCase):
    def test_one_for_the_same_image_below_one_when_smoothed_above_one_with_noise(self):
        x = images()
        self.assertAlmostEqual(hf_power(x, x).item(), 1.0, places=5)
        self.assertLess(hf_power(blur(x), x).item(), 0.5)
        self.assertGreater(hf_power(x + 0.2 * torch.randn_like(x), x).item(), 1.0)

    def test_only_the_frequencies_above_the_cutoff_count(self):
        x = images()
        smooth = F.interpolate(F.avg_pool2d(x, 8), scale_factor=8, mode="bilinear", align_corners=False)
        self.assertLess(hf_power(smooth, x, cutoff=0.45).item(), 0.05)  # almost nothing of the target's top band survives
        ratios = [hf_power(smooth, x, cutoff=c).item() for c in (0.01, 0.125, 0.45)]
        self.assertEqual(ratios, sorted(ratios, reverse=True))  # smoothing removes more of the higher bands


class ModuleTests(unittest.TestCase):
    def cfg(self, **kw) -> dict:
        return asdict(AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=False, lpips_net="none", **kw))

    def test_off_by_default_and_selected_by_mode(self):
        self.assertIsNone(LitAE(self.cfg()).train_freq_fn())
        for mode, fn in FREQ_LOSSES.items():
            self.assertIs(LitAE(self.cfg(fft_weight=0.5, fft_mode=mode)).train_freq_fn(), fn)

    def test_negative_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            LitAE(self.cfg(fft_weight=-1.0))

    def test_compiled_only_with_compile_loss(self):
        m = LitAE(asdict(AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=True, compile_loss=True, lpips_net="none", fft_weight=1.0)))
        self.assertIsNot(m.train_freq_fn(), FREQ_LOSSES["amp"])
        self.assertFalse(any("fft" in k or "_orig_mod" in k for k in m.state_dict()))


if __name__ == "__main__":
    unittest.main()
