"""Multi-head latent attention (DeepSeek-V2, https://arxiv.org/abs/2405.04434): keys and values are expanded from one low-rank
latent per token, so the generation cache holds the latent and a small shared rotary key instead of every head's keys and values."""

from __future__ import annotations

import torch
import torch.nn as nn

from zoo.nn.attention import attend
from zoo.nn.norm import normalize


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`rope.apply_rope`, kept apart from it: a kernel swapped in there for dense attention is not meant for MLA's slices."""
    a, b = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-b, a), dim=-1) * sin.to(x.dtype)


class MLA(nn.Module):
    """`kv_rank` is the latent's width and `rope_dim` the rotary part of each head (the `cos` / `sin` of the forward have that width)."""

    def __init__(self, dim: int, n_heads: int, kv_rank: int, rope_dim: int, *, eps: float = 1e-5, qk_norm: bool = False, attn_gate: bool = False):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.rank, self.rope_dim = kv_rank, rope_dim
        if self.rank <= 0 or self.rope_dim <= 0 or self.rope_dim > self.head_dim or self.rope_dim % 2:
            raise ValueError("MLA requires positive kv_rank and even rope_dim in 1..head_dim")
        self.content_dim = self.head_dim - self.rope_dim
        self.eps, self.qk_norm = eps, qk_norm
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wkv = nn.Linear(dim, self.rank + self.rope_dim, bias=False)
        self.wup = nn.Linear(self.rank, self.n_heads * (2 * self.head_dim - self.rope_dim), bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, self.n_heads, bias=False) if attn_gate else None

    def forward(self, x, cos, sin, cache=None, mask=None):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        qc, qr = q.split((self.content_dim, self.rope_dim), dim=-1)
        latent, kr = self.wkv(x).split((self.rank, self.rope_dim), dim=-1)
        kr = rotate(kr.unsqueeze(1), cos, sin)
        primed = cache is not None and "latent" in cache
        if cache is not None:
            if primed:
                assert t == 1, "with a primed cache, feed one token at a time"
                latent = torch.cat((cache["latent"], latent), dim=1)
                kr = torch.cat((cache["kr"], kr), dim=2)
            cache["latent"], cache["kr"] = latent, kr
        s = latent.shape[1]
        up = self.wup(latent).view(b, s, self.n_heads, 2 * self.head_dim - self.rope_dim).transpose(1, 2)
        kc, v = up.split((self.content_dim, self.head_dim), dim=-1)
        q = torch.cat((qc, rotate(qr, cos, sin)), dim=-1)
        k = torch.cat((kc, kr.expand(-1, self.n_heads, -1, -1)), dim=-1)
        if self.qk_norm:
            q, k = normalize(q, self.eps), normalize(k, self.eps)
        y = attend(q, k, v, mask, primed)
        if self.gate is not None:
            y = y * self.gate(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))
