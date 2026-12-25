"""`zoo.nn.image`'s decoder heads and PatchGAN."""

import unittest

import torch
import torch.nn as nn

from zoo.nn.image import PatchDiscriminator, hinge_gan_losses, refine_head, spatial_head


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


class RefineHeadTests(unittest.TestCase):
    def test_the_residual_starts_at_zero(self):
        head = refine_head(16, layers=3)
        self.assertEqual(head(torch.randn(2, 3, 16, 24)).abs().max().item(), 0.0)


class GANTests(unittest.TestCase):
    def test_one_backward_pass_keeps_the_two_gradients_apart(self):
        """The generator's term trains only what made `fake`; the discriminator's loss only the discriminator."""
        torch.manual_seed(0)
        disc = PatchDiscriminator(width=8)
        fake, real = torch.randn(2, 3, 32, 32, requires_grad=True), torch.randn(2, 3, 32, 32)
        g_adv, d_loss = hinge_gan_losses(disc, fake, real)
        g_adv.backward(retain_graph=True)
        self.assertGreater(fake.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in disc.parameters()))
        before = fake.grad.clone()
        d_loss.backward()
        torch.testing.assert_close(fake.grad, before)
        self.assertTrue(all(p.grad is not None for p in disc.parameters()))


if __name__ == "__main__":
    unittest.main()
