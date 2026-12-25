"""Causal multi-head self-attention with rotary embeddings, run by `F.scaled_dot_product_attention` (FlashAttention on CUDA in bf16)
or, for a `BlockMask`, by FlexAttention.

Options: `qk_norm` RMS-normalizes each head's queries and keys (Henry et al. 2020, https://arxiv.org/abs/2010.04245), `attn_gate`
scales each head's output by a sigmoid gate of the input (Qiu et al. 2025, https://arxiv.org/abs/2505.06708), and `value_residual`
mixes the first layer's values into this one's (Zhou et al. 2024, https://arxiv.org/abs/2410.17897). The forward also takes values
to add (`value_embedding`, see `zoo.nn.value_embeddings`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo.nn import rope
from zoo.nn.norm import normalize

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: BlockMask | torch.Tensor | None, primed: bool) -> torch.Tensor:
    """Scaled dot-product attention of (B, H, T, head_dim) queries over (B, H, S, head_dim) keys and values. With no `mask` it is
    causal, unless `primed`: one new query over a whole KV cache sees all of it. A boolean tensor mask goes to SDPA, a `BlockMask`
    to FlexAttention."""
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=not primed)
    if isinstance(mask, torch.Tensor):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    from torch.nn.attention.flex_attention import flex_attention

    return flex_attention(q, k, v, block_mask=mask)


class Attention(nn.Module):
    """`value_residual` is for this layer: it is off in the first one, which has no earlier values to mix in."""

    def __init__(self, dim: int, n_heads: int, *, eps: float = 1e-5, qk_norm: bool = False, attn_gate: bool = False, value_residual: bool = False):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.qk_norm, self.eps = qk_norm, eps
        self.gate = nn.Linear(dim, n_heads, bias=False) if attn_gate else None
        self.value_gate = nn.Parameter(torch.zeros(n_heads)) if value_residual else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: dict | None = None, mask: BlockMask | torch.Tensor | None = None, first_v=None, return_value=False, value_embedding=None) -> torch.Tensor:
        """Plain causal attention, or restricted by `mask` (see `attend`); with a `cache` (generation only) this layer's rotated
        keys and values so far are kept in it and the new queries attend over them. `first_v` is the first layer's values (for a
        value residual), and `return_value` also returns this layer's, before they join the cache."""
        b, t, _ = x.shape
        q, k, v = (w(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        if self.value_gate is not None:
            gate = self.value_gate.sigmoid().to(v.dtype)[None, :, None, None]
            v = (1 - gate) * v + gate * first_v
        if value_embedding is not None:
            v = v + value_embedding.to(v.dtype)
        original_v = v
        q, k = rope.apply_rope(q, cos, sin), rope.apply_rope(k, cos, sin)
        if self.qk_norm:
            q, k = normalize(q, self.eps), normalize(k, self.eps)
        primed = cache is not None and "k" in cache
        if cache is not None:
            if primed:
                assert t == 1, "with a primed cache, feed one token at a time"
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        y = attend(q, k, v, mask, primed)
        if self.gate is not None:
            y = y * self.gate(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        out = self.wo(y.transpose(1, 2).reshape(b, t, -1))
        return (out, original_v) if return_value else out
