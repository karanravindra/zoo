"""Multi-head latent attention with a compressed generation cache."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Parameter-free per-head RMS normalization."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-b, a), dim=-1) * sin.to(x.dtype)


class MLA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.dim // cfg.n_heads
        self.rank, self.rope_dim = cfg.kv_rank, cfg.rope_dim
        if self.rank <= 0 or self.rope_dim <= 0 or self.rope_dim > self.head_dim or self.rope_dim % 2:
            raise ValueError("MLA requires positive kv_rank and even rope_dim in 1..head_dim")
        self.content_dim = self.head_dim - self.rope_dim
        self.eps, self.qk_norm = cfg.norm_eps, cfg.qk_norm
        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wkv = nn.Linear(cfg.dim, self.rank + self.rope_dim, bias=False)
        self.wup = nn.Linear(self.rank, self.n_heads * (2 * self.head_dim - self.rope_dim), bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.gate = nn.Linear(cfg.dim, self.n_heads, bias=False) if cfg.attn_gate else None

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
        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=not primed)
        elif isinstance(mask, torch.Tensor):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            from torch.nn.attention.flex_attention import flex_attention

            y = flex_attention(q, k, v, block_mask=mask)
        if self.gate is not None:
            y = y * self.gate(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))
