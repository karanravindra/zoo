"""Rotary position embedding (Su et al. 2021, https://arxiv.org/abs/2104.09864), in the rotate-half convention.

Callers look `apply_rope` up on this module (`rope.apply_rope(...)`), so a faster kernel can be swapped in for a while by
replacing that one name (gpt's scoring does)."""

from __future__ import annotations

import torch


def rope_tables(head_dim: int, length: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin tables of shape (length, head_dim)."""
    freqs = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(length).float(), freqs)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim); cos / sin: (T, head_dim)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.type_as(x) + rotated * sin.type_as(x)
