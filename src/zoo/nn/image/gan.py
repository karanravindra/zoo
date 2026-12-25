"""A PatchGAN discriminator and its hinge losses, for training a generator and its discriminator with one optimizer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

GROUPS = 8  # GroupNorm groups in the discriminator


class PatchDiscriminator(nn.Module):
    """PatchGAN: 4x4 convs (three stride 2, then stride 1) with GroupNorm and LeakyReLU, one logit per patch."""

    def __init__(self, width: int = 64, channels: int = 3):
        super().__init__()
        if width % GROUPS:
            raise ValueError(f"disc_width must be a multiple of {GROUPS}, got {width}")
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(channels, w, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(w, 2 * w, 4, 2, 1), nn.GroupNorm(GROUPS, 2 * w), nn.LeakyReLU(0.2),
            nn.Conv2d(2 * w, 4 * w, 4, 2, 1), nn.GroupNorm(GROUPS, 4 * w), nn.LeakyReLU(0.2),
            nn.Conv2d(4 * w, 8 * w, 4, 1, 1), nn.GroupNorm(GROUPS, 8 * w), nn.LeakyReLU(0.2),
            nn.Conv2d(8 * w, 1, 4, 1, 1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def hinge_gan_losses(disc: nn.Module, fake: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`(generator term, discriminator loss)`. The generator's term runs through the discriminator with its parameters detached, so one backward pass over their (weighted) sum trains the generator on
    the generator term and the discriminator on its own hinge loss: no gradient crosses from one to the other."""
    frozen = {k: v.detach() for k, v in disc.named_parameters()}
    g_adv = -functional_call(disc, frozen, (fake,)).mean()  # the generator's term: no gradient reaches the discriminator
    d_loss = F.relu(1 - disc(real)).mean() + F.relu(1 + disc(fake.detach())).mean()
    return g_adv, d_loss
