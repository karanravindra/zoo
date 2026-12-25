"""The SwiGLU MLP (Shazeer 2020, https://arxiv.org/abs/2002.05202), bias-free as in Llama."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, dim, bias=False)  # down

    def forward(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:  # `stats`: only a mixture of experts fills it
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
