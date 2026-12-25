"""The tokenizer's latent bottleneck (`--quantizer`): tanh-bounded continuous tokens, or finite scalar quantization."""

from __future__ import annotations

import torch
import torch.nn as nn

from kernels import titok as metal


class Bottleneck(nn.Module):
    """Tokens (..., C) before the bottleneck -> tokens in [-1, 1]. `fsq` snaps each channel to one of `levels[i]` values."""

    def __init__(self, kind: str, levels: tuple[int, ...], mps_kernels: str = "off"):
        super().__init__()
        self.kind = kind
        self.mps_kernels = mps_kernels
        if kind == "fsq":
            lv = torch.tensor(levels)
            self.register_buffer("levels", lv, persistent=False)  # follow from the config, so the state dict stays free of them
            self.register_buffer("half_width", lv // 2, persistent=False)
            self.register_buffer("basis", torch.cumprod(torch.tensor([1, *levels[:-1]]), 0), persistent=False)
            if mps_kernels != "off":
                # The FSQ bounds are constant. Avoid dispatching small operations every batch.
                half, offset, shift = self._bounds()
                self.register_buffer("bound", half, persistent=False)
                self.register_buffer("offset", offset, persistent=False)
                self.register_buffer("shift", shift, persistent=False)

    def _bounds(self):
        half = (self.levels - 1) * (1 - 1e-3) / 2
        offset = (self.levels % 2 == 0).float() * 0.5
        return half, offset, (offset / half).atanh()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float()
        if self.kind == "none":
            return z.tanh()
        if metal.enabled(self.mps_kernels, z) and self.bound.dtype == torch.float32:
            half, offset, shift = self.bound, self.offset, self.shift
        else:
            half, offset, shift = self._bounds()
        z = (z + shift).tanh() * half - offset
        return (z + (z.round() - z).detach()) / self.half_width

    def to_indices(self, q: torch.Tensor) -> torch.Tensor:
        digits = (q * self.half_width + self.half_width).round().long()
        return (digits * self.basis).sum(-1)
