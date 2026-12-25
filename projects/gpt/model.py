"""A Llama-style decoder: pre-norm RMSNorm, rotary embeddings, SwiGLU, bias-free linears, tied input/output embedding (untied with `tie_embeddings=False`).

The layers are `zoo.nn`'s; this file maps the `Config` onto their arguments and composes them into `Block` and `Llama`, with
the KV-cache generation. A new architecture option is a layer in `zoo.nn`, its fields in `Config`, its place here, and its
entry in `config.VARIANTS`.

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
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from zoo.nn.attention import Attention
from zoo.nn.deltanet import GatedDeltaNet
from zoo.nn.masks import build_masks, causal_mask
from zoo.nn.mhc import HyperConnection
from zoo.nn.mla import MLA
from zoo.nn.mlp import SwiGLU
from zoo.nn.moe import MoE
from zoo.nn.ngram import NgramEmbedding
from zoo.nn.norm import RMSNorm
from zoo.nn.registers import Registers, expanded_length
from zoo.nn.rope import rope_tables
from zoo.nn.value_embeddings import ValueEmbeddings

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


def attention_layer(cfg: Config, layer: int) -> nn.Module:
    """The sequence mixer of 0-indexed `layer`: gated DeltaNet in `delta_layers`, else MLA or multi-head attention."""
    if layer in cfg.delta_layers:
        return GatedDeltaNet(cfg.dim, cfg.n_heads, eps=cfg.norm_eps)
    if cfg.attention == "mla":
        return MLA(cfg.dim, cfg.n_heads, cfg.kv_rank, cfg.rope_dim, eps=cfg.norm_eps, qk_norm=cfg.qk_norm, attn_gate=cfg.attn_gate)
    return Attention(cfg.dim, cfg.n_heads, eps=cfg.norm_eps, qk_norm=cfg.qk_norm, attn_gate=cfg.attn_gate, value_residual=cfg.value_residual and layer > 0)


def mlp_layer(cfg: Config, layer: int) -> nn.Module:
    """A mixture of experts in `moe_layers`, else SwiGLU."""
    if layer in cfg.moe_layers:
        return MoE(cfg.dim, cfg.moe_experts, cfg.moe_top_k, cfg.moe_hidden, n_shared=cfg.moe_shared, impl=cfg.moe_impl)
    return SwiGLU(cfg.dim, cfg.hidden_dim)


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int = 0):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.delta = layer in cfg.delta_layers
        self.value_residual = cfg.value_residual
        self.attn = attention_layer(cfg, layer)
        self.mlp_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = mlp_layer(cfg, layer)
        if cfg.mhc_streams:
            self.attn_mhc = HyperConnection(cfg.dim, cfg.mhc_streams, iters=cfg.mhc_iters, eps=cfg.norm_eps)
            self.mlp_mhc = HyperConnection(cfg.dim, cfg.mhc_streams, iters=cfg.mhc_iters, eps=cfg.norm_eps)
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
        if cfg.ngram_order or cfg.smear:
            self.ngram = NgramEmbedding(cfg.dim, cfg.ngram_order, cfg.ngram_buckets, smear=cfg.smear, eot_id=cfg.eot_id, doc_mask=cfg.doc_mask)
        self.registers = Registers(cfg.dim, cfg.register_count, cfg.register_every, eot_id=cfg.eot_id) if cfg.register_count else None
        self.value_embeddings = ValueEmbeddings(cfg.dim, cfg.n_layers, cfg.n_heads, cfg.vocab_size) if cfg.value_embeddings else None
        self.in_proj = nn.Linear(cfg.dim, cfg.dim, bias=False) if cfg.input_proj else None
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False) if not cfg.tie_embeddings or cfg.untie_step else None
        self.classifier_untied = not cfg.tie_embeddings
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        rope_dim = cfg.rope_dim if cfg.attention == "mla" else cfg.head_dim
        rope_length = expanded_length(cfg.block_size, cfg.register_count, cfg.register_every)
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
        """`zoo.nn.masks.causal_mask` with this model's end-of-text id."""
        return causal_mask(idx, self.cfg.eot_id, window, docs, prefix)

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
        prefix = self.cfg.register_count if self.cfg.persistent_prefix else 0
        mask = local_mask = None  # for the global layers (None: plain causal flash attention) and for the windowed ones
        if not pos:
            if self.cfg.fast_doc_mask and docs and idx.device.type == "cuda":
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
        if self.cfg.mhc_streams:
            x = x.unsqueeze(2).expand(-1, -1, self.cfg.mhc_streams, -1)
        first_v = None
        special = bool(self.cfg.delta_layers) or bool(self.cfg.mhc_streams) or self.cfg.value_residual or self.value_embeddings is not None
        reset = idx.eq(self.cfg.eot_id) if docs else None
        for i, block in enumerate(self.blocks):
            args = (x, cos, sin, cache[i] if cache is not None else None, local_mask if i in local else mask, stats)
            if special:
                x = block(*args, reset=reset, first_v=first_v, value_embedding=self.value_embeddings, idx=idx, layer=i)
                if self.cfg.value_residual:
                    x, first_v = x
            else:
                x = block(*args)
        if self.cfg.mhc_streams:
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
