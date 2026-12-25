"""A frozen `projects/gpt` model for interpretability, with the MLP of every layer exposed.

Built from the same `zoo.nn` layers as `gpt/model.py`'s `Llama`, with the same parameter names, so a gpt checkpoint loads as
is. It implements the dense model only: full causal attention, optionally limited to each token's own document with `eot_id`
(as `doc_mask` does), with the output embedding tied or not. `load_gpt` refuses a checkpoint that uses any other option. The
block is pre-norm: `x += attn(attn_norm(x)); h = mlp_norm(x); x += mlp(h)`. Transcoders read `h` and write `mlp(h)`.
`forward(idx, mlp_fn=...)` replaces `mlp(h)` of layer i by `mlp_fn(i, h)`; `collect` gathers `(h, mlp(h))` per layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo.nn.attention import Attention
from zoo.nn.mlp import SwiGLU
from zoo.nn.norm import RMSNorm
from zoo.nn.rope import rope_tables

UNSUPPORTED = {  # gpt config fields this model does not implement, each with the value that leaves the option off
    "attention": "mha", "attn_gate": False, "qk_norm": False, "delta_net_layers": "", "mhc_streams": 0, "register_count": 0, "ngram_order": 0, "smear": False,
    "value_residual": False, "value_embeddings": False, "moe_experts": 0, "global_layers": "", "input_proj": False, "untie_step": 0,
}


class Block(nn.Module):
    def __init__(self, dim: int, hidden: int, n_heads: int, eps: float):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(dim, eps), Attention(dim, n_heads, eps=eps)
        self.mlp_norm, self.mlp = RMSNorm(dim, eps), SwiGLU(dim, hidden)


class GPT(nn.Module):
    def __init__(self, dim: int, n_layers: int, vocab_size: int, hidden: int, n_heads: int, theta: float = 10_000.0, eps: float = 1e-5, tie: bool = True, eot_id: int | None = None):
        super().__init__()
        self.eot_id = eot_id  # set: attention stays inside a document (an end-of-text token opens the next one)
        self.dim, self.n_layers, self.vocab_size, self.theta = dim, n_layers, vocab_size, theta
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.lm_head = None if tie else nn.Linear(dim, vocab_size, bias=False)
        self.blocks = nn.ModuleList(Block(dim, hidden, n_heads, eps) for _ in range(n_layers))
        self.norm = RMSNorm(dim, eps)

    def forward(self, idx: torch.Tensor, mlp_fn=None, collect: list | None = None) -> torch.Tensor:
        """Normed final hidden states (B, T, dim)."""
        x = self.tok_emb(idx)
        mask = None
        if self.eot_id is not None:  # a dense mask on every device: the model runs uncompiled, where the BlockMask of `zoo.nn.masks` (FlexAttention) is slow
            doc, t = (idx == self.eot_id).cumsum(1), idx.shape[1]
            causal = torch.ones(t, t, dtype=torch.bool, device=idx.device).tril()
            mask = (causal & (doc[:, :, None] == doc[:, None, :]))[:, None]
        cos, sin = (t.to(idx.device) for t in rope_tables(self.blocks[0].attn.head_dim, idx.shape[1], self.theta))  # computed on the CPU, as gpt's are
        for i, blk in enumerate(self.blocks):
            x = x + blk.attn(blk.attn_norm(x), cos, sin, mask=mask)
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
    used = [f"{name}={cfg[name]!r}" for name, off in UNSUPPORTED.items() if cfg.get(name, off) != off]  # a field the checkpoint predates was off
    if used:
        raise SystemExit(f"interp supports dense full-attention GPTs only; {path} uses {', '.join(used)}")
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
