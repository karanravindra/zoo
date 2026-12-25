"""The tokenizer's mixture of experts (`--moe-*`): the `MoE` layer and `make_moe`, which decides which block gets one. Settings are checked in `config.check_ae`."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import AEConfig

from zoo.nn.mlp import SwiGLU


class MoE(nn.Module):
    """A mixture-of-experts MLP in the style of DeepSeekMoE: `shared` experts every token passes through (one SwiGLU `shared` experts wide, the same
    function as that many summed), plus `experts` routed SwiGLU experts of hidden size `hidden`.

    Two routings, both with static shapes (they compile, CUDA graphs included). `token`: a softmax router, each token uses its `top_k` best experts, weighted
    by their score (not renormalised). On CUDA with bf16 only the chosen experts are computed, by the Triton kernels of `zoo.kernels.gmm` (the same as `projects/gpt`'s);
    otherwise every expert is evaluated and the unchosen ones multiplied by zero, which costs the compute of all of them. `expert` (expert choice, Zhou et al. 2022): each expert takes its `top_k * n / experts` best-scoring tokens of
    each sequence, so only those are computed, the load is even by construction and nothing needs a balance loss; a token can be taken by none or by several."""

    routed = None  # `zoo.kernels.gmm.routed_mlp`, imported by the first MoE that can use it, so that a dense model never loads Triton

    def __init__(self, dim: int, hidden: int, experts: int, shared: int, top_k: int, routing: str, impl: str = "dense"):
        super().__init__()
        self.experts, self.top_k, self.routing, self.impl = experts, top_k, routing, impl
        if routing == "token" and impl in ("auto", "triton") and MoE.routed is None:
            try:
                from zoo.kernels.gmm import routed_mlp

                MoE.routed = staticmethod(routed_mlp)
            except ImportError:
                if impl == "triton":
                    raise
        self.gate = nn.Linear(dim, experts, bias=False)  # the router
        self.shared = SwiGLU(dim, shared * hidden) if shared else None
        self.w1 = nn.Parameter(torch.empty(experts, hidden, dim))  # gate
        self.w3 = nn.Parameter(torch.empty(experts, hidden, dim))  # up
        self.w2 = nn.Parameter(torch.empty(experts, dim, hidden))  # down
        for w in (self.w1, self.w3, self.w2):  # nn.Linear's default
            bound = w.shape[-1] ** -0.5
            nn.init.uniform_(w, -bound, bound)

    def uses_triton(self, x: torch.Tensor) -> bool:
        """Whether the routed experts run on the Triton kernels for activations like `x`: `triton` on CUDA with bf16 or fp16 (in training anything else is an error, in eval it falls back to the masked path), `auto` on CUDA with bf16."""
        if self.routing != "token" or self.impl == "dense":
            return False
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        if self.impl == "triton":
            ok = x.device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
            if not ok and self.training:  # training is where a silent fallback would hide a slow run; scoring, sampling and summaries may run anywhere, in fp32
                raise ValueError(f"--moe-impl triton needs CUDA and bf16 or fp16 (got {x.device.type}, {dtype})")
            return ok
        return MoE.routed is not None and x.device.type == "cuda" and dtype == torch.bfloat16

    def forward(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        b, n, d = x.shape
        scores = self.gate(x).float().softmax(-1)  # (b, n, experts)
        if self.routing == "token":
            weight, picked = scores.topk(self.top_k, dim=-1)
            if self.uses_triton(x):  # the (token, k) slots sorted by expert, no padding; the kernels gather, apply the chosen experts and combine
                dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
                slots = picked.reshape(-1)
                order = slots.argsort(stable=True)
                counts = torch.zeros(self.experts, dtype=torch.long, device=x.device).scatter_add_(0, slots, torch.ones_like(slots))
                back = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=x.device))  # where each slot went
                w1, w3, w2 = (w.to(dtype) for w in (self.w1, self.w3, self.w2))
                y = MoE.routed(x.reshape(-1, d).to(dtype), order, back, weight.reshape(-1), counts.cumsum(0).to(torch.int32), w1, w3, w2, self.top_k, dtype).view(b, n, d).to(x.dtype)
            else:
                gates = torch.zeros_like(scores).scatter(-1, picked, weight)
                h = F.silu(torch.einsum("bnd,ehd->bneh", x, self.w1)) * torch.einsum("bnd,ehd->bneh", x, self.w3)
                y = torch.einsum("bneh,edh->bnd", h * gates.unsqueeze(-1).to(h.dtype), self.w2).to(x.dtype)
            if stats is not None:  # the balance loss of each sequence (Switch / DeepSeekMoE eq. 12-14) averaged over the batch, and the load imbalance of the batch
                chosen = torch.zeros_like(scores).scatter(-1, picked, 1.0)
                f = chosen.mean(1) * (self.experts / self.top_k)  # 1 for an expert used as much as the average
                load = chosen.sum((0, 1)).detach()
                stats.append(((f * scores.mean(1)).sum(-1).mean(), (load.max() - load.mean()) / load.mean()))
        else:
            c = min(n, max(1, round(n * self.top_k / self.experts)))
            g, idx = scores.transpose(1, 2).topk(c, dim=-1)  # (b, experts, c): each expert's best tokens and their scores
            rows = (idx + torch.arange(b, device=x.device)[:, None, None] * n).transpose(0, 1).reshape(self.experts, b * c)  # their rows of x.view(b * n, d), expert-major
            xs = x.reshape(b * n, d)[rows]  # (experts, b * c, d): one batched matmul per projection, on cuBLAS
            h = F.silu(torch.bmm(xs, self.w1.transpose(1, 2))) * torch.bmm(xs, self.w3.transpose(1, 2))
            out = torch.bmm(h, self.w2.transpose(1, 2)) * g.transpose(0, 1).reshape(self.experts, b * c, 1).to(h.dtype)
            y = torch.zeros(b * n, d, dtype=x.dtype, device=x.device).index_add_(0, rows.reshape(-1), out.reshape(-1, d).to(x.dtype)).view(b, n, d)
        return y if self.shared is None else y + self.shared(x)


def make_moe(c: AEConfig, side: str, layer: int) -> MoE | None:
    """The experts of block `layer` of the encoder or decoder (`side`), or None for a dense block."""
    if not c.moe_experts or layer < c.moe_first_dense or c.moe_in not in ("both", side):
        return None
    mult = c.moe_expert_mult or 1 / (c.moe_shared + c.moe_top_k)
    hidden = max(32, int(c.width * c.mlp_ratio * 2 / 3 * mult / 32 + 0.5) * 32)  # SwiGLU hidden size that keeps the parameter count of the dense GELU MLP at mult = 1
    return MoE(c.width, hidden, c.moe_experts, c.moe_shared, c.moe_top_k, c.moe_routing, c.moe_impl)
