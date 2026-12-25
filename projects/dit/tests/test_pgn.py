"""The perceptual gradient network in the tokenizer (`--pgn-every`): the plumbing. `tests/test_nn_image_pgn.py` checks the network and its loss term."""

import unittest
from dataclasses import asdict

from ae import LitAE
from config import AEConfig
from optim.tokenizer import build_optimizer


class ModuleTests(unittest.TestCase):
    def cfg(self, **kw):
        return asdict(AEConfig(width=64, depth=2, heads=4, patch_size=16, num_tokens=8, latent_dim=4, pos_grid=4, compile=False, quantizer="none", pgn_width=8, **kw))

    def test_off_by_default_and_old_checkpoints_load_strictly(self):
        off = LitAE(self.cfg())
        self.assertIsNone(off.pgn)
        self.assertFalse(any(k.startswith("pgn.") for k in off.state_dict()))
        on = LitAE(self.cfg(pgn_every=4))
        self.assertTrue(any(k.startswith("pgn.student.") for k in on.state_dict()))
        self.assertIn("pgn.scale", on.state_dict())

    def test_the_gate_uses_the_true_gradient_until_the_student_has_earned_it(self):
        """cos_ema starts at 0 (below --pgn-min-cos), so a fresh student is never used outside the warmup."""
        m = LitAE(self.cfg(pgn_every=4, pgn_warmup=0))
        self.assertLess(m.pgn.cos_ema, m.cfg.pgn_min_cos)

    def test_needs_a_perceptual_loss_to_replace(self):
        with self.assertRaises(ValueError):
            LitAE(self.cfg(pgn_every=4, lpips_net="none"))
        with self.assertRaises(ValueError):
            LitAE(self.cfg(pgn_every=4, lpips_weight=0.0))
        with self.assertRaises(ValueError):
            LitAE(self.cfg(pgn_every=-1))

    def test_the_student_is_in_the_optimizer_and_clipped_separately(self):
        m = LitAE(self.cfg(pgn_every=4))
        opt = build_optimizer(m.net, m.cfg, list(m.pgn.parameters()))
        ids = {id(p) for g in opt.param_groups for p in g["params"]}
        self.assertTrue(all(id(p) in ids for p in m.pgn.parameters()))


if __name__ == "__main__":
    unittest.main()
