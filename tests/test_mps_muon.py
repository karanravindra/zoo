"""`zoo.kernels.mps.MetalMuon`'s orthogonalisation against `newton_schulz_`."""

import unittest

import torch

from zoo.kernels.mps import APPLE_SILICON, MetalMuon
from zoo.training.optim import _NS_COEFFICIENTS, newton_schulz_


@unittest.skipUnless(APPLE_SILICON and torch.backends.mps.is_available(), "requires Apple Silicon")
class MetalMuonTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_orthogonalization(self):
        args = (_NS_COEFFICIENTS, 5, 1e-7)
        for rows, cols in ((128, 128), (128, 256), (256, 128), (384, 128), (32, 128)):
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(4, rows, cols, device="mps", dtype=torch.bfloat16)
                x[0].zero_()
                reference = newton_schulz_(x.clone(), *args)
                result = MetalMuon._orthogonalize(x, *args)
                torch.testing.assert_close(result[0], reference[0], atol=0, rtol=0)
                diff = (result.float() - reference.float()).norm() / reference.float().norm()
                self.assertLess(diff.item(), 0.01)
