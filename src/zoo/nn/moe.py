"""A mixture-of-experts MLP in the DeepSeekMoE layout (Dai et al. 2024, https://arxiv.org/abs/2401.06066).

The routed experts run on the Triton kernels of `zoo.kernels.gmm` on CUDA with bf16 (imported when the first such layer is
built), else on torch's `grouped_mm` or a loop of matmuls."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo.nn.mlp import SwiGLU


def compute_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype matmuls run in: autocast's when it is on, else the tensor's own."""
    device = x.device.type
    return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else x.dtype


GROUP_ALIGN = 16  # rows; grouped GEMM wants every expert's group of tokens aligned to 16 bytes (8 rows of bf16), the backward pass included


class Experts(nn.Module):
    """The routed experts of one layer: SwiGLU MLPs of hidden size `moe_hidden`, their weights stacked in (experts, out, in) tensors.

    Three ways to apply them, with the same result. On CUDA with bf16 the Triton kernels of `zoo.kernels.gmm` run the whole routed MLP of the layer (`routed_triton`: the gather of each token's rows, the experts and the weighted
    combine, fused; the offsets stay on the device, so no shape depends on the routing, nothing syncs with the host and it compiles, into a CUDA graph too). Otherwise `forward` takes the tokens already sorted by
    expert (one row per token and expert it uses) and the number of rows of each expert, and applies the experts with torch's `grouped_mm` (the groups padded to `GROUP_ALIGN` rows in a buffer of static size; on an RTX 5070 Ti
    (sm_120) it is a loop of one GEMM per expert and copies the group offsets to the host, so no CUDA graph) or with a loop of one matmul per expert."""

    loop_disabled = False
    routed = None  # `zoo.kernels.gmm.routed_mlp`, imported by the first model that can use it, so that a dense model never loads Triton for it

    def __init__(self, dim: int, n_experts: int, hidden: int, impl: str = "auto"):
        super().__init__()
        if impl in ("auto", "triton") and Experts.routed is None:
            try:
                from zoo.kernels.gmm import routed_mlp

                Experts.routed = staticmethod(routed_mlp)
            except ImportError:
                if impl == "triton":
                    raise
        if not Experts.loop_disabled:  # `torch.compiler.disable` imports torch._dynamo, a second of startup that a dense model never needs; a model with experts gets it here, before it can be compiled
            Experts.loop = torch.compiler.disable(Experts.loop)  # the split sizes change every batch: compiled, it would recompile each time; this way it is an eager island in the compiled model
            Experts.loop_disabled = True
        self.impl = impl  # auto, triton, grouped or loop
        e, d, h = n_experts, dim, hidden
        self.w1 = nn.Parameter(torch.empty(e, h, d))  # gate
        self.w3 = nn.Parameter(torch.empty(e, h, d))  # up
        self.w2 = nn.Parameter(torch.empty(e, d, h))  # down
        for w in (self.w1, self.w3, self.w2):  # a model that scales its residual outputs' init by depth does it to w2 too
            nn.init.normal_(w, std=0.02)

    def uses_triton(self, x: torch.Tensor) -> bool:
        """Whether the experts run on the Triton kernels for activations like `x`: `triton` always (it needs CUDA and bf16 or fp16), `auto` on CUDA with bf16."""
        if self.impl == "triton":
            if x.device.type != "cuda" or compute_dtype(x) not in (torch.bfloat16, torch.float16):
                raise ValueError(f"moe impl 'triton' needs CUDA and bf16 or fp16 (got {x.device.type}, {compute_dtype(x)})")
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
    """A DeepSeekMoE layer (Dai et al. 2024, eq. 9-11): `n_shared` experts that every token passes through, plus `n_experts`
    routed ones of which a token uses the `top_k` with the highest softmax score of a linear router, their output weighted
    by that score (not renormalised). The shared experts are one SwiGLU `n_shared` experts wide, which is the same
    function as that many separate ones summed. Each expert has `expert_hidden` hidden units.

    In training (`stats` given) it also reports the expert-level balance loss (eq. 12-14) of each sequence, averaged over
    the batch, and the load imbalance of the batch."""

    def __init__(self, dim: int, n_experts: int, top_k: int, expert_hidden: int, *, n_shared: int = 2, impl: str = "auto"):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.gate = nn.Linear(dim, n_experts, bias=False)  # the router
        self.shared = SwiGLU(dim, n_shared * expert_hidden) if n_shared else None
        self.experts = Experts(dim, n_experts, expert_hidden, impl)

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
