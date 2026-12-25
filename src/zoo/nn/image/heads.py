"""Convolutional output heads of an image decoder. Both are plain `nn.Sequential`s, so their parameter names are the layer indices."""

from __future__ import annotations

import torch.nn as nn


def spatial_head(dim: int, width: int, patch_size: int, channels: int = 3) -> nn.Sequential:
    """Turn a (B, dim, h, w) patch feature grid into a (B, channels, h * patch_size, w * patch_size) image with learned 2x upsampling stages."""
    layers: list[nn.Module] = [nn.Conv2d(dim, width, 1), nn.SiLU()]
    scale = patch_size
    while scale % 2 == 0:
        # Learn distinct features at each subpixel while mixing neighboring positions at the current scale.
        layers += [nn.Conv2d(width, 4 * width, 3, padding=1), nn.PixelShuffle(2), nn.SiLU()]
        scale //= 2
    if scale > 1:  # handle patch sizes that aren't powers of two
        layers.append(nn.Upsample(scale_factor=scale, mode="nearest"))
    layers.append(nn.Conv2d(width, channels, 3, padding=1))
    return nn.Sequential(*layers)


def refine_head(width: int, layers: int = 3, channels: int = 3) -> nn.Sequential:
    """`layers` (at least 2) 3x3 convolutions with SiLU between them, on the image itself, to be added to it as a residual. The last one starts at zero, so the head starts as the identity."""
    n = max(2, layers)
    modules: list[nn.Module] = [nn.Conv2d(channels, width, 3, padding=1), nn.SiLU()]
    for _ in range(n - 2):
        modules += [nn.Conv2d(width, width, 3, padding=1), nn.SiLU()]
    last = nn.Conv2d(width, channels, 3, padding=1)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*modules, last)
