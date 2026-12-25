"""The frequency-domain loss in the tokenizer (`--fft-weight`, `--fft-mode`). `tests/test_nn_image_losses.py` checks the losses themselves."""

import unittest
from dataclasses import asdict

from ae import LitAE
from config import AEConfig

from zoo.nn.image import FREQ_LOSSES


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
