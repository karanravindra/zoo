"""The frozen LPIPS network, as a perceptual loss or metric."""

from __future__ import annotations

import torch.nn as nn


def build_lpips(net: str, device) -> nn.Module:
    """The frozen LPIPS network `net` (vgg, alex or squeeze) in eval mode on `device`; its torchvision weights download on first use."""
    import warnings

    import lpips

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # lpips calls torchvision with the deprecated `pretrained` argument
        model = lpips.LPIPS(net=net, verbose=False)
    return model.to(device).eval().requires_grad_(False)
