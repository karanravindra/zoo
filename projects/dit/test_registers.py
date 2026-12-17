"""ViT registers in the tokenizer (`--enc-registers`, `--dec-registers`)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from ae import TiTok  # noqa: E402
from config import AEConfig  # noqa: E402


def make(**kw) -> TiTok:
    c = AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=False, quantizer="none", **kw)
    torch.manual_seed(0)
    return TiTok(c).eval()


class RegisterTests(unittest.TestCase):
    def test_zero_registers_changes_nothing(self):
        """No parameters are added at 0 (older checkpoints load strictly), and the output is that of a model that never had the option."""
        base = make()
        self.assertFalse(any("registers" in k for k in base.state_dict()))
        x = torch.randn(2, 3, 64, 64)
        torch.testing.assert_close(base(x), make(enc_registers=0, dec_registers=0)(x))

    def test_old_checkpoint_loads_and_new_keys_are_reported(self):
        old, new = make(), make(enc_registers=2, dec_registers=3)
        missing = new.load_state_dict(old.state_dict(), strict=False).missing_keys
        self.assertEqual(sorted(missing), ["decoder.registers", "encoder.registers"])
        self.assertEqual(new.encoder.registers.shape, (1, 2, 64))
        self.assertEqual(new.decoder.registers.shape, (1, 3, 64))

    def test_shapes_and_effect(self):
        x = torch.randn(2, 3, 64, 64)
        for kw in ({"enc_registers": 4}, {"dec_registers": 4}, {"enc_registers": 2, "dec_registers": 5}):
            m, base = make(**kw), make()
            self.assertEqual(m.encode(x).shape, (2, 8, 4))  # the latent tokens, whatever the registers
            self.assertEqual(m(x).shape, x.shape)
            self.assertFalse(torch.allclose(m(x), base(x)), kw)  # registers take part in the attention

    def test_registers_get_gradients_with_rope_and_other_sizes(self):
        for rope in (False, True):
            m = make(enc_registers=2, dec_registers=2, rope=rope).train()
            for size in (64, 32):
                x = torch.randn(2, 3, size, size)
                m.zero_grad()
                m(x).square().mean().backward()
                self.assertGreater(m.encoder.registers.grad.abs().sum().item(), 0)
                self.assertGreater(m.decoder.registers.grad.abs().sum().item(), 0)

    def test_encoder_reads_the_latent_slots_not_the_last_tokens(self):
        """The sequence is patches | latents | registers: the kept outputs are the 8 right after the 16 patches (the registers' come last and are dropped)."""
        m = make(enc_registers=3)
        x = torch.randn(1, 3, 64, 64)
        seen = {}
        m.encoder.blocks[-1].register_forward_hook(lambda mod, inp, out: seen.update(out=out))  # returns None: the output stays
        got = m.encoder(x)
        self.assertEqual(seen["out"].shape[1], 16 + 8 + 3)
        keep = lambda t: m.encoder.proj(m.encoder.norm(t))  # noqa: E731
        torch.testing.assert_close(got, keep(seen["out"][:, 16:24]))
        self.assertFalse(torch.allclose(got, keep(seen["out"][:, -8:])))

    def test_negative_is_rejected(self):
        with self.assertRaises(ValueError):
            make(enc_registers=-1)


if __name__ == "__main__":
    unittest.main()
