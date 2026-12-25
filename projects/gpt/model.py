"""A Llama-style decoder: pre-norm RMSNorm, rotary embeddings, SwiGLU, bias-free linears, tied input/output embedding (untied with `tie_embeddings=False`).

Attention is `F.scaled_dot_product_attention`, which runs FlashAttention on CUDA in bf16. With `doc_mask` a token only
sees its own document and attention goes through FlexAttention instead (a BlockMask skips what the mask rules out). With
`global_layers` only the listed layers keep full attention and the rest see the last `window` tokens (also FlexAttention).

With `moe_experts` the MLP of every layer after the first `moe_first_dense` is a DeepSeekMoE layer (`MoE`): shared experts
every token uses, plus small routed experts of which each token uses its top `moe_top_k`.

`forward` returns the final normed hidden states, not logits: the training loss is computed from them and
`classifier_weight` by a cut cross-entropy, so the (batch, block, vocab) logits never exist. `logits` projects hidden
states when they are needed (sampling, one position at a time). With `moe_stats` it also returns the routers' balance
loss and load imbalance, for the training step.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_tables(head_dim: int, block_size: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin tables of shape (block_size, head_dim) for the rotate-half convention."""
    freqs = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(block_size).float(), freqs)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim); cos / sin: (T, head_dim)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.type_as(x) + rotated * sin.type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int = 0):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        self.n_heads, self.head_dim = cfg.n_heads, cfg.dim // cfg.n_heads
        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.qk_norm, self.eps = getattr(cfg, "qk_norm", False), cfg.norm_eps
        self.gate = nn.Linear(cfg.dim, cfg.n_heads, bias=False) if getattr(cfg, "attn_gate", False) else None
        self.value_gate = nn.Parameter(torch.zeros(cfg.n_heads)) if getattr(cfg, "value_residual", False) and layer else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: dict | None = None, mask: BlockMask | torch.Tensor | None = None, first_v=None, return_value=False, value_embedding=None) -> torch.Tensor:
        """Plain causal attention; with a `mask` (the document mask) FlexAttention, or dense SDPA off CUDA; with a
        `cache` (generation only) this layer's rotated keys and values so far are kept in it and the new queries
        attend over them."""
        b, t, _ = x.shape
        q, k, v = (w(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        if self.value_gate is not None:
            gate = self.value_gate.sigmoid().to(v.dtype)[None, :, None, None]
            v = (1 - gate) * v + gate * first_v
        if value_embedding is not None:
            v = v + value_embedding.to(v.dtype)
        original_v = v
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.qk_norm:
            from mla import normalize

            q, k = normalize(q, self.eps), normalize(k, self.eps)
        primed = cache is not None and "k" in cache
        if cache is not None:
            if primed:
                assert t == 1, "with a primed cache, feed one token at a time"
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=not primed)
        elif isinstance(mask, torch.Tensor):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:  # a BlockMask
            from torch.nn.attention.flex_attention import flex_attention

            y = flex_attention(q, k, v, block_mask=mask)
        if self.gate is not None:
            y = y * self.gate(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        out = self.wo(y.transpose(1, 2).reshape(b, t, -1))
        return (out, original_v) if return_value else out


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config, hidden: int = 0):
        super().__init__()
        hidden = hidden or cfg.hidden_dim
        self.w1 = nn.Linear(cfg.dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(cfg.dim, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, cfg.dim, bias=False)  # down

    def forward(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:  # `stats`: only a mixture of experts fills it
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def compute_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype matmuls run in: autocast's when it is on, else the tensor's own."""
    device = x.device.type
    return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else x.dtype


GROUP_ALIGN = 16  # rows; grouped GEMM wants every expert's group of tokens aligned to 16 bytes (8 rows of bf16), the backward pass included


class Experts(nn.Module):
    """The routed experts of one layer: SwiGLU MLPs of hidden size `moe_hidden`, their weights stacked in (experts, out, in) tensors.

    Three ways to apply them, with the same result. On CUDA with bf16 the Triton kernels of `zoo.gmm` (`src/zoo/gmm.py`) run the whole routed MLP of the layer (`routed_triton`: the gather of each token's rows, the experts and the weighted
    combine, fused; the offsets stay on the device, so no shape depends on the routing, nothing syncs with the host and it compiles, into a CUDA graph too). Otherwise `forward` takes the tokens already sorted by
    expert (one row per token and expert it uses) and the number of rows of each expert, and applies the experts with torch's `grouped_mm` (the groups padded to `GROUP_ALIGN` rows in a buffer of static size; on an RTX 5070 Ti
    (sm_120) it is a loop of one GEMM per expert and copies the group offsets to the host, so no CUDA graph) or with a loop of one matmul per expert."""

    loop_disabled = False
    routed = None  # `zoo.gmm.routed_mlp`, imported by the first model that can use it, so that a dense model never loads Triton for it

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.moe_impl in ("auto", "triton") and Experts.routed is None:
            try:
                from zoo.gmm import routed_mlp

                Experts.routed = staticmethod(routed_mlp)
            except ImportError:
                if cfg.moe_impl == "triton":
                    raise
        if not Experts.loop_disabled:  # `torch.compiler.disable` imports torch._dynamo, a second of startup that a dense model never needs; a model with experts gets it here, before it can be compiled
            Experts.loop = torch.compiler.disable(Experts.loop)  # the split sizes change every batch: compiled, it would recompile each time; this way it is an eager island in the compiled model
            Experts.loop_disabled = True
        self.impl = cfg.moe_impl
        e, d, h = cfg.moe_experts, cfg.dim, cfg.moe_hidden
        self.w1 = nn.Parameter(torch.empty(e, h, d))  # gate
        self.w3 = nn.Parameter(torch.empty(e, h, d))  # up
        self.w2 = nn.Parameter(torch.empty(e, d, h))  # down
        for w in (self.w1, self.w3, self.w2):  # `Llama` scales w2's init by depth, as it does for the dense MLP's
            nn.init.normal_(w, std=0.02)

    def uses_triton(self, x: torch.Tensor) -> bool:
        """Whether the experts run on the Triton kernels for activations like `x`: `triton` always (it needs CUDA and bf16 or fp16), `auto` on CUDA with bf16."""
        if self.impl == "triton":
            if x.device.type != "cuda" or compute_dtype(x) not in (torch.bfloat16, torch.float16):
                raise ValueError(f"moe_impl 'triton' needs CUDA and bf16 or fp16 (got {x.device.type}, {compute_dtype(x)})")
            return True
        return self.impl == "auto" and Experts.routed is not None and x.device.type == "cuda" and compute_dtype(x) == torch.bfloat16

    def routed_triton(self, x: torch.Tensor, order: torch.Tensor, back: torch.Tensor, weight: torch.Tensor, counts: torch.Tensor, top_k: int) -> torch.Tensor:
        """x: (tokens, dim); order: the (token, k) slots sorted by expert and back its inverse; weight: (tokens, top_k) routing weights; counts: (experts,) rows per expert. Returns (tokens, dim): the
        weighted sum of each token's top_k experts, summed in float32 and returned in the compute dtype (the caller rounds to it anyway, and a half-size output is a half-size gradient for the backward kernels to gather)."""
        dtype = compute_dtype(x)
        w1, w3, w2 = (w.to(dtype) for w in (self.w1, self.w3, self.w2))
        return Experts.routed(x.to(dtype), order, back, weight.reshape(-1), counts.cumsum(0).to(torch.int32), w1, w3, w2, top_k, dtype)

    def forward(self, x: torch.Tensor, expert: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """x: (M, dim) rows sorted by expert; expert: (M,) the expert of each row; counts: (experts,) rows per expert."""
        grouped = self.impl == "grouped" or (self.impl == "auto" and x.device.type == "cuda" and compute_dtype(x) == torch.bfloat16)
        return self.grouped(x, expert, counts) if grouped else self.loop(x, counts)

    def loop(self, x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        out = []
        for e, rows in enumerate(x.split(counts.tolist())):  # an expert that got no token multiplies zero rows
            out.append(F.linear(F.silu(F.linear(rows, self.w1[e])) * F.linear(rows, self.w3[e]), self.w2[e]))
        return torch.cat(out)

    def grouped(self, x: torch.Tensor, expert: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        m, n_experts, dtype = len(x), len(counts), compute_dtype(x)
        padded = (counts + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN
        ends = padded.cumsum(0)
        rank = torch.arange(m, device=x.device) - (counts.cumsum(0) - counts)[expert]  # the row's place among its expert's
        dest = ends[expert] - padded[expert] + rank  # its row in the padded buffer
        rows = (m + n_experts * (GROUP_ALIGN - 1) + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN + GROUP_ALIGN  # at most the padding, and a spare group so that offs[-1] < rows, as the kernel requires
        buf = x.new_zeros(rows, x.shape[1], dtype=dtype).index_copy(0, dest, x.to(dtype))
        offs = ends.to(torch.int32)
        w1, w3, w2 = (w.to(dtype).transpose(-2, -1) for w in (self.w1, self.w3, self.w2))  # grouped_mm wants (experts, in, out)
        h = F.silu(F.grouped_mm(buf, w1, offs=offs)) * F.grouped_mm(buf, w3, offs=offs)
        return F.grouped_mm(h, w2, offs=offs).index_select(0, dest)


class MoE(nn.Module):
    """A DeepSeekMoE layer (Dai et al. 2024, eq. 9-11): `moe_shared` experts that every token passes through, plus `moe_experts`
    routed ones of which a token uses the `moe_top_k` with the highest softmax score of a linear router, their output weighted
    by that score (not renormalised). The shared experts are one SwiGLU `moe_shared` experts wide, which is the same
    function as that many separate ones summed.

    In training (`stats` given) it also reports the expert-level balance loss (eq. 12-14) of each sequence, averaged over
    the batch, and the load imbalance of the batch."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.n_experts, self.top_k = cfg.moe_experts, cfg.moe_top_k
        self.gate = nn.Linear(cfg.dim, cfg.moe_experts, bias=False)  # the router
        self.shared = SwiGLU(cfg, cfg.moe_shared * cfg.moe_hidden) if cfg.moe_shared else None
        self.experts = Experts(cfg)

    def forward(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        b, t, d = x.shape
        flat_x = x.reshape(-1, d)
        scores = self.gate(flat_x).float().softmax(-1)  # (tokens, experts)
        weight, picked = scores.topk(self.top_k, dim=-1)  # (tokens, top_k)
        picked_flat = picked.reshape(-1)
        order = picked_flat.argsort(stable=True)  # slots (token, k) sorted by expert
        counts = torch.zeros(self.n_experts, dtype=torch.long, device=x.device).scatter_add_(0, picked_flat, torch.ones_like(picked_flat))
        back = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=x.device))  # where each slot went
        if self.experts.uses_triton(flat_x):
            y = self.experts.routed_triton(flat_x, order, back, weight, counts, self.top_k).type_as(x)  # gathers, applies the experts and combines in fused kernels
        else:
            routed = self.experts(flat_x.index_select(0, order // self.top_k), picked_flat[order], counts)  # (tokens * top_k, dim), in sorted order
            routed = routed.index_select(0, back).view(-1, self.top_k, d)
            y = (routed.float() * weight.unsqueeze(-1)).sum(1).type_as(x)
        if self.shared is not None:
            y = y + self.shared(flat_x)
        if stats is not None:
            chosen = torch.zeros(b, t, self.n_experts, device=x.device).scatter_(2, picked.view(b, t, -1), 1.0)  # (b, t, experts): 1 where token t uses the expert
            f = chosen.mean(1) * (self.n_experts / self.top_k)  # eq. 13: 1 for an expert used as much as the average
            p = scores.view(b, t, -1).mean(1)  # eq. 14
            load = chosen.sum((0, 1)).detach()
            stats.append(((f * p).sum(-1).mean(), (load.max() - load.mean()) / load.mean()))  # eq. 12 without alpha_1; (max load - mean load) / mean load
        return y.view(b, t, d)


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int = 0):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.delta = layer in getattr(cfg, "delta_layers", frozenset())
        self.value_residual = getattr(cfg, "value_residual", False)
        if self.delta:
            from deltanet import GatedDeltaNet

            self.attn = GatedDeltaNet(cfg)
        elif getattr(cfg, "attention", "mha") == "mla":
            from mla import MLA

            self.attn = MLA(cfg)
        else:
            self.attn = Attention(cfg, layer)
        self.mlp_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = MoE(cfg) if layer in cfg.moe_layers else SwiGLU(cfg)
        if getattr(cfg, "mhc_streams", 0):
            from mhc import HyperConnection

            self.attn_mhc = HyperConnection(cfg)
            self.mlp_mhc = HyperConnection(cfg)
        else:
            self.attn_mhc = self.mlp_mhc = None

    def forward(self, x, cos, sin, cache=None, mask=None, stats=None, reset=None, first_v=None, value_embedding=None, idx=None, layer=0) -> torch.Tensor:
        branch, routing = self.attn_mhc.read(x) if self.attn_mhc is not None else (x, None)
        branch = self.attn_norm(branch)
        if self.delta:
            out = self.attn(branch, reset=reset, cache=cache)
        elif self.value_residual or value_embedding is not None:
            embedded = value_embedding(idx, branch, layer) if value_embedding is not None else None
            result = self.attn(branch, cos, sin, cache, mask, first_v=first_v, return_value=self.value_residual, value_embedding=embedded)
            if self.value_residual:
                out, value = result
            else:
                out = result
            if self.value_residual and first_v is None:
                first_v = value
        else:
            out = self.attn(branch, cos, sin, cache, mask)
        x = self.attn_mhc.write(x, out, routing) if self.attn_mhc is not None else x + out
        branch, routing = self.mlp_mhc.read(x) if self.mlp_mhc is not None else (x, None)
        out = self.mlp(self.mlp_norm(branch), stats)
        x = self.mlp_mhc.write(x, out, routing) if self.mlp_mhc is not None else x + out
        return (x, first_v) if self.value_residual else x


class Llama(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.ngram = None
        if getattr(cfg, "ngram_order", 0) or getattr(cfg, "smear", False):
            from ngram import NgramEmbedding

            self.ngram = NgramEmbedding(cfg)
        self.registers = None
        if getattr(cfg, "register_count", 0):
            from registers import Registers

            self.registers = Registers(cfg)
        self.value_embeddings = None
        if getattr(cfg, "value_embeddings", False):
            from value_embeddings import ValueEmbeddings

            self.value_embeddings = ValueEmbeddings(cfg)
        self.in_proj = nn.Linear(cfg.dim, cfg.dim, bias=False) if cfg.input_proj else None
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False) if not cfg.tie_embeddings or cfg.untie_step else None
        self.classifier_untied = not cfg.tie_embeddings
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        rope_dim = cfg.rope_dim if getattr(cfg, "attention", "mha") == "mla" else cfg.dim // cfg.n_heads
        if self.registers is not None:
            from registers import expanded_length

            rope_length = expanded_length(cfg, cfg.block_size)
        else:
            rope_length = cfg.block_size
        cos, sin = rope_tables(rope_dim, rope_length, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # Variant modules own their initializers (notably zero routing/value gates).
        skip = ["ngram", "registers", "value_embeddings"]
        for i, block in enumerate(self.blocks):
            skip.extend((f"blocks.{i}.attn_mhc", f"blocks.{i}.mlp_mhc"))
            if block.delta:
                skip.append(f"blocks.{i}.attn")
        for name, module in self.named_modules():
            if not any(name == prefix or name.startswith(prefix + ".") for prefix in skip):
                self._init(module)
        for name, p in self.named_parameters():  # GPT-2 style: scale the residual-branch outputs by depth
            if name.endswith(("wo.weight", "w2.weight", "experts.w2")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    @property
    def classifier_weight(self) -> torch.Tensor:
        """(vocab, dim) output projection: the input embedding when tied, else its own `lm_head`."""
        return self.lm_head.weight if self.classifier_untied else self.tok_emb.weight

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.classifier_weight)

    def causal_mask(self, idx: torch.Tensor, window: int = 0, docs: bool = False, prefix: int = 0) -> BlockMask | torch.Tensor:
        """Causal attention, optionally limited to the last `window` tokens and/or to the token's own document: a
        FlexAttention BlockMask on CUDA, the same mask as a dense boolean (B, 1, T, T) tensor elsewhere (FlexAttention
        is only fast compiled, and has no CPU backward).

        With `docs`: an end-of-text token closes a document as a target, but as an input it starts the next one (that is
        how generation begins), so it opens the new document here. Tokens before the first end-of-text of a window form
        a document whose beginning is out of view. Built inside `forward`, so under `compile` it is part of the graph."""
        doc = (idx == self.cfg.eot_id).cumsum(1) if docs or prefix else None

        def mask_mod(b, h, q_idx, kv_idx):
            keep = q_idx >= kv_idx
            if doc is not None:
                q_doc = doc[b, q_idx.clamp(max=idx.shape[1] - 1)]
                kv_doc = doc[b, kv_idx.clamp(max=idx.shape[1] - 1)]
            if window:
                in_window = q_idx - kv_idx < window
                if prefix:
                    in_window = in_window | ((kv_idx < prefix) & (q_doc == kv_doc))
                keep = keep & in_window
            if docs:
                keep = keep & (q_doc == kv_doc)
            return keep & (q_idx < idx.shape[1]) & (kv_idx < idx.shape[1])

        b, t = idx.shape
        if idx.device.type == "cuda":
            from torch.nn.attention.flex_attention import create_block_mask

            return create_block_mask(mask_mod, b, 1, t, t, device=idx.device)
        rows, pos = torch.arange(b, device=idx.device), torch.arange(t, device=idx.device)
        return mask_mod(rows[:, None, None], 0, pos[None, :, None], pos[None, None, :])[:, None]

    def forward(self, idx: torch.Tensor, cache: list[dict] | None = None, moe_stats: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """idx: (B, T) token ids, T <= block_size. Returns the normed hidden states (B, T, dim).

        With `moe_stats` (a model with mixture-of-experts layers, in training) it returns `(hidden, balance, imbalance)`:
        the routers' balance loss `sum_i f_i P_i` summed over the MoE layers (each 1 when the load is even), and their
        load imbalance (max load - mean load) / mean load, averaged over the layers.

        `cache` is a KV cache for generation, a list with one dict per block (start with empty dicts). The first call
        primes it with the whole context; later calls pass only the new token, whose position is the cache length.
        The cached length plus T must stay <= block_size. Document boundaries and the window apply with or without a cache."""
        t = idx.shape[1]
        pos = cache[0].get("pos", 0) if cache else 0
        if cache is not None and pos and (self.registers is not None or t > 1):
            full = torch.cat((cache[0]["text"], idx), dim=1)
            for entry in cache:
                entry.clear()
            result = self.forward(full, cache, moe_stats)
            if moe_stats:
                return result[0][:, -t:], *result[1:]
            return result[:, -t:]
        if cache is not None:
            cache[0]["text"] = torch.cat((cache[0]["text"], idx), dim=1) if pos else idx
        x = self.tok_emb(idx)
        if self.in_proj is not None:
            x = self.in_proj(x)
        if self.ngram is not None:
            x = self.ngram(x, idx, cache[0] if cache is not None else None)
        readout = None
        if self.registers is not None:
            x, idx, readout = self.registers(x, idx, cache[0] if cache is not None else None)
        t = idx.shape[1]
        docs, local, window = self.cfg.doc_mask, self.cfg.window_layers, self.cfg.window
        prefix = self.cfg.register_count if getattr(self.cfg, "persistent_prefix", False) else 0
        mask = local_mask = None  # for the global layers (None: plain causal flash attention) and for the windowed ones
        if not pos:
            if getattr(self.cfg, "fast_doc_mask", False) and docs and idx.device.type == "cuda":
                from attention_mask import build_masks

                mask, local_mask = build_masks(idx, self.cfg.eot_id, window if local else None, prefix=prefix)
            else:
                mask = self.causal_mask(idx, docs=True) if docs else None
                local_mask = self.causal_mask(idx, window, docs, prefix) if local else None
        if docs:
            if cache:
                positions = torch.arange(pos, pos + t, device=idx.device)
                start = torch.where(idx == self.cfg.eot_id, positions, -1).amax(dim=1)
                if pos:
                    start = torch.maximum(start, cache[0]["document_start"])
                    keys = torch.arange(pos + t, device=idx.device)
                    mask = keys[None, None, None, :] >= start[:, None, None, None]
                cache[0]["document_start"] = start
        if pos and local:  # one new token: it sees the last `window` keys (itself included), and its own document if `docs`
            local_mask = torch.arange(pos + t, device=idx.device)[None, None, None, :] >= pos + t - window
            if mask is not None:
                local_mask = local_mask & mask
        if cache:
            cache[0]["pos"] = pos + t
        cos, sin = self.rope_cos[pos : pos + t], self.rope_sin[pos : pos + t]
        stats = [] if moe_stats else None
        if getattr(self.cfg, "mhc_streams", 0):
            x = x.unsqueeze(2).expand(-1, -1, self.cfg.mhc_streams, -1)
        first_v = None
        special = bool(getattr(self.cfg, "delta_layers", ())) or bool(getattr(self.cfg, "mhc_streams", 0)) or getattr(self.cfg, "value_residual", False) or self.value_embeddings is not None
        reset = idx.eq(self.cfg.eot_id) if docs else None
        for i, block in enumerate(self.blocks):
            args = (x, cos, sin, cache[i] if cache is not None else None, local_mask if i in local else mask, stats)
            if special:
                x = block(*args, reset=reset, first_v=first_v, value_embedding=self.value_embeddings, idx=idx, layer=i)
                if getattr(self.cfg, "value_residual", False):
                    x, first_v = x
            else:
                x = block(*args)
        if getattr(self.cfg, "mhc_streams", 0):
            x = x.mean(dim=2)
        if readout is not None:
            x = x.index_select(1, readout)
        if not moe_stats:
            return self.norm(x)
        balance, imbalance = (torch.stack(v) for v in zip(*stats))
        return self.norm(x), balance.sum(), imbalance.mean()

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Append up to `max_new_tokens` sampled tokens to idx (B, T); temperature 0 is greedy.

        `repetition_penalty` > 1 discourages every token already in idx (prompt and generated): its logit is divided by
        the penalty when positive and multiplied by it when negative (Keskar et al., CTRL). 1 = off.

        Stops once every row has produced `eos_id`; a finished row is padded with it. Each step runs the one new token
        against the KV cache, through the eager `forward` (a compiled module would recompile at every length). Once the
        context reaches `block_size` the cache is dropped and every step recomputes the last `block_size` tokens."""
        was_training = self.training
        self.eval()
        bs = self.cfg.block_size
        cache = [{} for _ in self.blocks]
        done = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
        for step in range(max_new_tokens):
            if cache is not None and idx.shape[1] > bs:
                cache = None  # context is full: fall back to the sliding window
            if cache is None:
                h = self.forward(idx[:, -bs:])
            else:
                h = self.forward(idx if step == 0 else idx[:, -1:], cache)
            logits = self.logits(h[:, -1]).float()  # (B, vocab), last position only
            if repetition_penalty != 1.0:
                seen = logits.gather(1, idx)
                logits.scatter_(1, idx, torch.where(seen > 0, seen / repetition_penalty, seen * repetition_penalty))
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, -float("inf"))
                nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            if eos_id is not None:
                nxt = nxt.masked_fill(done[:, None], eos_id)
                done |= nxt[:, 0] == eos_id
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and done.all():
                break
        self.train(was_training)
        return idx
