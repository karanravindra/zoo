"""Positions, for both stages: the DiT's fixed sin-cos table and 2D RoPE over a square token grid, the tokenizer's 2D RoPE over an h x w patch grid plus unrotated tokens (`--rope`), and its learned position
grid resized to the image. All coordinates are normalised to `REF_GRID`, so a position keeps its place at any resolution."""

from __future__ import annotations

import torch
import torch.nn.functional as F

REF_GRID = 16  # every grid spans this many position units, whatever its resolution: 8x8 and 16x16 are the same picture sampled twice


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding of a grid x grid token layout, (1, grid*grid, dim). Cell centres sit at
    (i + 0.5) * REF_GRID / grid, so layouts of different resolution share one coordinate range."""
    def one_d(d: int, pos: torch.Tensor) -> torch.Tensor:
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2))
        out = pos.double().flatten()[:, None] * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)

    pos = (torch.arange(grid) + 0.5) * REF_GRID / grid
    ys, xs = torch.meshgrid(pos, pos, indexing="ij")
    return torch.cat([one_d(dim // 2, ys), one_d(dim // 2, xs)], dim=1).float()[None]


def rope_2d(head_dim: int, grid: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Axial 2D rotary embedding of a grid x grid layout: (cos, sin), each (grid*grid, head_dim / 2). The first half of the angles
    turns with the row, the second with the column, at the same normalised coordinates as `sincos_2d`."""
    quarter = head_dim // 4
    omega = 1.0 / theta ** (torch.arange(quarter, dtype=torch.float64) / quarter)
    pos = (torch.arange(grid) + 0.5) * REF_GRID / grid
    ys, xs = torch.meshgrid(pos, pos, indexing="ij")
    angle = torch.cat([ys.flatten()[:, None] * omega, xs.flatten()[:, None] * omega], dim=1)
    return angle.cos().float(), angle.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, heads, N, head_dim): rotate the pairs (x[i], x[i + head_dim / 2]) by the angles."""
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rope_table(head_dim: int, h: int, w: int, extra: int, device, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each (h*w + extra, head_dim / 2): axial 2D angles for the h x w patch tokens (the first half of the angles turns with the
    row, the second with the column, at coordinates normalised to REF_GRID), and the identity for the `extra` tokens after them (the latents)."""
    quarter = head_dim // 4
    omega = 1.0 / theta ** (torch.arange(quarter, dtype=torch.float32, device=device) / quarter)
    ys = (torch.arange(h, device=device) + 0.5) * REF_GRID / h
    xs = (torch.arange(w, device=device) + 0.5) * REF_GRID / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    angle = torch.cat([yy.flatten()[:, None] * omega, xx.flatten()[:, None] * omega], dim=1)
    pad = torch.zeros(extra, angle.shape[1], device=device)
    angle = torch.cat([angle, pad])
    return angle.cos(), angle.sin()


def grid_tokens(grid: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The learned (1, C, G, G) position grid resized to h x w patches, as (1, h*w, C)."""
    if tuple(grid.shape[-2:]) != (h, w):
        grid = F.interpolate(grid, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
    return grid.flatten(2).transpose(1, 2)
