"""A frozen copy of a `projects/gpt` model for interpretability, with the MLP of every layer exposed.

Same parameter names as `gpt/model.py`'s `Llama` (dense; full causal attention, optionally limited to each token's own
document with `eot_id`, as `doc_mask` does), so a gpt checkpoint loads as is. The block is
pre-norm: `x += attn(attn_norm(x)); h = mlp_norm(x); x += mlp(h)`. Transcoders read `h` and write `mlp(h)`.
`forward(idx, mlp_fn=...)` replaces `mlp(h)` of layer i by `mlp_fn(i, h)`; `collect` gathers `(h, mlp(h))` per layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope(x: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate-half RoPE on (B, H, T, head_dim)."""
    t, hd = x.shape[-2], x.shape[-1]
    freqs = 1.0 / theta ** (torch.arange(0, hd, 2, device=x.device).float() / hd)
    ang = torch.outer(torch.arange(t, device=x.device).float(), freqs)
    ang = torch.cat([ang, ang], -1)
    x1, x2 = x.chunk(2, -1)
    return x * ang.cos().type_as(x) + torch.cat([-x2, x1], -1) * ang.sin().type_as(x)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int, theta: float):
        super().__init__()
        self.n_heads, self.theta = n_heads, theta
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(dim, dim, bias=False) for _ in range(4))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (w(x).view(b, t, self.n_heads, -1).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        y = F.scaled_dot_product_attention(rope(q, self.theta), rope(k, self.theta), v, attn_mask=mask, is_causal=mask is None)
        return self.wo(y.transpose(1, 2).reshape(b, t, d))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(dim, hidden, bias=False), nn.Linear(dim, hidden, bias=False), nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, dim: int, hidden: int, n_heads: int, theta: float, eps: float):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(dim, eps), Attention(dim, n_heads, theta)
        self.mlp_norm, self.mlp = RMSNorm(dim, eps), SwiGLU(dim, hidden)


class GPT(nn.Module):
    def __init__(self, dim: int, n_layers: int, vocab_size: int, hidden: int, n_heads: int, theta: float = 10_000.0, eps: float = 1e-5, tie: bool = True, eot_id: int | None = None):
        super().__init__()
        self.eot_id = eot_id  # set: attention stays inside a document (an end-of-text token opens the next one)
        self.dim, self.n_layers, self.vocab_size = dim, n_layers, vocab_size
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.lm_head = None if tie else nn.Linear(dim, vocab_size, bias=False)
        self.blocks = nn.ModuleList(Block(dim, hidden, n_heads, theta, eps) for _ in range(n_layers))
        self.norm = RMSNorm(dim, eps)

    def forward(self, idx: torch.Tensor, mlp_fn=None, collect: list | None = None) -> torch.Tensor:
        """Normed final hidden states (B, T, dim)."""
        x = self.tok_emb(idx)
        mask = None
        if self.eot_id is not None:
            doc, t = (idx == self.eot_id).cumsum(1), idx.shape[1]
            causal = torch.ones(t, t, dtype=torch.bool, device=idx.device).tril()
            mask = (causal & (doc[:, :, None] == doc[:, None, :]))[:, None]
        for i, blk in enumerate(self.blocks):
            x = x + blk.attn(blk.attn_norm(x), mask)
            h = blk.mlp_norm(x)
            y = blk.mlp(h) if mlp_fn is None else mlp_fn(i, h)
            if collect is not None:
                collect.append((h, y))
            x = x + y
        return self.norm(x)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.tok_emb.weight if self.lm_head is None else self.lm_head.weight)


def load_gpt(path: str, ema: bool = True) -> tuple[GPT, dict]:
    """(frozen eval-mode GPT, the run's config dict) from a Lightning checkpoint of `projects/gpt`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["hyper_parameters"]["cfg"]
    if cfg.get("moe_experts") or cfg.get("global_layers") or cfg.get("input_proj"):
        raise SystemExit("interp supports dense full-attention GPTs without input_proj (no MoE, global_layers)")
    sd = {k.removeprefix("net."): v for k, v in ck["state_dict"].items()}
    if ema and "EMA" in ck.get("callbacks", {}):  # the shadow holds the parameters in state_dict order, then the buffers
        shadow = ck["callbacks"]["EMA"]["shadow"]
        sd = dict(zip(sd, shadow[: len(sd)]))
    net = GPT(cfg["dim"], cfg["n_layers"], cfg["vocab_size"], sd["blocks.0.mlp.w1.weight"].shape[0], cfg["dim"] // cfg["head_dim"],
              cfg.get("rope_theta", 10_000.0), cfg.get("norm_eps", 1e-5), cfg.get("tie_embeddings", True), cfg["eot_id"] if cfg.get("doc_mask") else None)
    net.load_state_dict(sd)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval(), cfg
