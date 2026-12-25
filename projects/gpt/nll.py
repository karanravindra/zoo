"""Fused kernels for scoring: the per-token cross-entropy and top-1 hits of a classifier projection, the RMSNorm, the rotary embedding and the SwiGLU gate and up projections.

The projection is a bf16 tensor-core matmul with the float32 accumulate (as training's autocast does it) and the logsumexp, argmax and target logit are taken from its tiles as they are
produced (`nll_hits`); `nll_hits_unfused` is the plain version, a matmul into float32 logits and one Triton pass over each row, where `torch.logsumexp` + `argmax` would make several
passes over the logits (and a float32 matmul is not on the tensor cores at all).

The norm is eight eager kernels over the float32 residual stream (`float`, `pow`, `mean`, `add`, `rsqrt`, `mul`, a round to the input's dtype, the weight, and then the cast to bf16
that autocast puts in front of the next linear): `fuse_norms` swaps them for one."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from model import apply_rope as _eager_rope  # bound now, before `fused_rope` replaces it in `model`


@triton.jit
def _row_nll_hit(logits, targets, nll, hit, vocab, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ptr = logits + row.to(tl.int64) * stride
    target = tl.load(targets + row)
    cols = tl.arange(0, BLOCK)
    m = tl.full([], float("-inf"), tl.float32)
    s = tl.zeros([], tl.float32)
    arg = tl.zeros([], tl.int32)
    for start in range(0, vocab, BLOCK):  # online softmax: the running max, the sum of exp(x - max) and the first index of the max
        c = start + cols
        x = tl.load(ptr + c, mask=c < vocab, other=float("-inf"))
        block_max = tl.max(x, 0)
        arg = tl.where(block_max > m, tl.argmax(x, 0) + start, arg)
        new = tl.maximum(m, block_max)
        s = s * tl.exp(m - new) + tl.sum(tl.exp(x - new), 0)
        m = new
    tl.store(nll + row, m + tl.log(s) - tl.load(ptr + target))
    tl.store(hit + row, (arg == target).to(tl.int8))


@triton.jit
def _fused_nll_hit(h, w, y, nll, hit, M, N, K, sh, sw, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < M
    target = tl.load(y + rows, mask=rmask, other=0)
    m = tl.full([BLOCK_M], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK_M], tl.float32)
    best = tl.zeros([BLOCK_M], tl.int32)
    tgt = tl.zeros([BLOCK_M], tl.float32)
    for n0 in range(0, N, BLOCK_N):  # a tile of logits (BLOCK_M tokens x BLOCK_N classes) is a matmul over K, kept in registers: it is folded into the online softmax and never stored
        cols = n0 + tl.arange(0, BLOCK_N)
        cmask = cols < N
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(h + rows[:, None].to(tl.int64) * sh + ks[None, :], mask=rmask[:, None] & (ks[None, :] < K), other=0.0)
            b = tl.load(w + cols[None, :].to(tl.int64) * sw + ks[:, None], mask=cmask[None, :] & (ks[:, None] < K), other=0.0)
            acc = tl.dot(a, b, acc)
        acc = tl.where(cmask[None, :], acc, float("-inf"))
        tile_max = tl.max(acc, 1)
        best = tl.where(tile_max > m, tl.argmax(acc, 1).to(tl.int32) + n0, best)  # the first index of the maximum: a later tile must beat it
        new_m = tl.maximum(m, tile_max)
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(acc - new_m[:, None]), 1)
        m = new_m
        tgt += tl.sum(tl.where(cols[None, :] == target[:, None], acc, 0.0), 1)
    tl.store(nll + rows, m + tl.log(s) - tgt, mask=rmask)
    tl.store(hit + rows, (best == target).to(tl.int8), mask=rmask)


def nll_hits(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy (nats) and top-1 correctness of the next-token predictions of hidden states `h` (N, dim) against the classifier `w` (V, dim) for targets `y` (N,), both
    matrices bf16, without ever writing the (N, V) logits: one kernel multiplies tiles of them and folds each into a running softmax. About a third faster than the matmul and
    the pass over its logits (`nll_hits_unfused`) at V = 32768, and several times at the small ones; the logits agree with the matmul's to float32 accumulation order (4e-6 in a loss)."""
    n, dim = h.shape
    vocab = w.shape[0]
    if not h.is_cuda or dim < 16 or h.stride(-1) != 1 or w.stride(-1) != 1:
        return nll_hits_unfused(h, w, y)
    nll = torch.empty(n, device=h.device, dtype=torch.float32)
    hit = torch.empty(n, device=h.device, dtype=torch.int8)
    big = dim * vocab >= 1 << 22  # tuned on an RTX 5070 Ti over dim 64-640 and vocab 4096-32768: small tiles, and fewer warps and stages for the small problems
    _fused_nll_hit[(triton.cdiv(n, 32),)](h, w, y, nll, hit, n, vocab, dim, h.stride(0), w.stride(0), BLOCK_M=32, BLOCK_N=128, BLOCK_K=32, num_warps=4 if big else 2, num_stages=3 if big else 2)
    return nll, hit.bool()


def nll_hits_unfused(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor, max_logits: int = 1 << 27) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy (nats) and top-1 correctness of the next-token predictions of hidden states `h` (N, dim) against the classifier
    `w` (V, dim) for targets `y` (N,), both matrices bf16. `max_logits` bounds the float32 logits held at a time (512 MB)."""
    n, vocab = len(y), w.shape[0]
    nll = torch.empty(n, device=h.device, dtype=torch.float32)
    hit = torch.empty(n, device=h.device, dtype=torch.int8)
    rows = max(256, max_logits // vocab)
    block = min(4096, triton.next_power_of_2(vocab))
    for a in range(0, n, rows):
        logits = torch.mm(h[a : a + rows], w.T, out_dtype=torch.float32)
        _row_nll_hit[(len(logits),)](logits, y[a : a + rows], nll[a : a + rows], hit[a : a + rows], vocab, logits.stride(0), BLOCK=block, num_warps=8 if block >= 4096 else 4)
    return nll, hit.bool()


@triton.jit
def _rmsnorm_bf16(x, w, out, dim, eps, BLOCK: tl.constexpr, X_BF16: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    xf = tl.load(x + row.to(tl.int64) * dim + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(xf * xf, 0) / dim + eps)
    y = xf * scale
    if X_BF16:
        y = _round_bf16(y)  # `RMSNorm`: rounded to the input's dtype (a float32 input stays as it is), then the (float32) weight
    y = y * tl.load(w + cols, mask=mask, other=0.0)
    tl.store(out + row.to(tl.int64) * dim + cols, y.to(tl.bfloat16), mask=mask)  # the cast that autocast does in front of the next linear


def rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`RMSNorm(x)` rounded to bf16, in one pass: what the next autocast linear receives from the eager norm."""
    x = x.contiguous()
    out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    dim = x.shape[-1]
    block = triton.next_power_of_2(dim)
    _rmsnorm_bf16[(x.numel() // dim,)](x, weight, out, dim, eps, BLOCK=block, X_BF16=x.dtype == torch.bfloat16, num_warps=4 if block <= 2048 else 8)
    return out


@triton.jit
def _add_rmsnorm_bf16(x, h, w, total, out, dim, eps, BLOCK: tl.constexpr, SUM_BF16: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    at = row.to(tl.int64) * dim + cols
    s = tl.load(x + at, mask=mask, other=0.0).to(tl.float32) + tl.load(h + at, mask=mask, other=0.0).to(tl.float32)
    if SUM_BF16:
        s = _round_bf16(s)  # the residual sum in the dtype the eager `x + h` has
    tl.store(total + at, s.to(total.dtype.element_ty), mask=mask)
    scale = tl.rsqrt(tl.sum(s * s, 0) / dim + eps)
    y = s * scale
    if SUM_BF16:
        y = _round_bf16(y)
    y = y * tl.load(w + cols, mask=mask, other=0.0)
    tl.store(out + at, y.to(tl.bfloat16), mask=mask)


def add_rmsnorm_bf16(x: torch.Tensor, h: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """`x + h` and `RMSNorm(x + h)` rounded to bf16, in one pass: the residual add and the norm that follows it."""
    x, h = x.contiguous(), h.contiguous()
    dtype = torch.result_type(x, h)
    total = torch.empty(x.shape, device=x.device, dtype=dtype)
    out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    dim = x.shape[-1]
    block = triton.next_power_of_2(dim)
    _add_rmsnorm_bf16[(x.numel() // dim,)](x, h, weight, total, out, dim, eps, BLOCK=block, SUM_BF16=dtype == torch.bfloat16, num_warps=4 if block <= 2048 else 8)
    return total, out


class _Pending:
    """`x + h`, not added yet: the next norm adds them in the pass that normalizes the sum (see `fuse_norms`)."""

    __slots__ = ("x", "h")

    def __init__(self, x: torch.Tensor, h: torch.Tensor):
        self.x, self.h = x, h


def fuse_norms(net) -> None:
    """Run the norms of `net` (a `Llama`) with `rmsnorm_bf16` and its SwiGLU layers' gate and up projections with `swiglu_bf16`, in place, for scoring under bf16 autocast: every norm but the one before a mixture of experts (whose
    grouped matmuls take their input as it is) feeds an autocast linear or the bf16 classifier. Changes the results by float rounding only (the order of the sum).

    A model without mixture-of-experts layers also gets its residual adds fused into the norm after them (`add_rmsnorm_bf16`): a block returns its two addends as a `_Pending`, which `Llama.forward`
    hands to the next block (or to the final norm), and that one adds and normalizes them in a single pass. Nothing else of the network sees a `_Pending`."""
    from model import MoE

    cfg = net.cfg
    if any((getattr(cfg, "delta_layers", ()), getattr(cfg, "mhc_streams", 0), getattr(cfg, "register_count", 0), getattr(cfg, "ngram_order", 0), getattr(cfg, "smear", False), getattr(cfg, "value_residual", False), getattr(cfg, "value_embeddings", False))):
        return

    def fused(norm):
        return lambda x: rmsnorm_bf16(x, norm.weight, norm.eps)

    def fused_block(block):
        an, mn = block.attn_norm, block.mlp_norm

        def forward(x, cos, sin, cache=None, mask=None, stats=None):
            if isinstance(x, _Pending):
                x, n = add_rmsnorm_bf16(x.x, x.h, an.weight, an.eps)
            else:
                n = rmsnorm_bf16(x, an.weight, an.eps)
            x, n = add_rmsnorm_bf16(x, block.attn(n, cos, sin, cache, mask), mn.weight, mn.eps)
            return _Pending(x, block.mlp(n, stats))

        return forward

    dense = not any(isinstance(block.mlp, MoE) for block in net.blocks)
    norm = net.norm
    net.norm.forward = (lambda x: add_rmsnorm_bf16(x.x, x.h, norm.weight, norm.eps)[1] if isinstance(x, _Pending) else rmsnorm_bf16(x, norm.weight, norm.eps)) if dense else fused(norm)
    for block in net.blocks:
        if dense:
            block.forward = fused_block(block)
        else:
            block.attn_norm.forward = fused(block.attn_norm)
        if not isinstance(block.mlp, MoE):
            if not dense:
                block.mlp_norm.forward = fused(block.mlp_norm)
            mlp = block.mlp
            w1, w3 = (w.weight.detach().to(torch.bfloat16).contiguous() for w in (mlp.w1, mlp.w3))  # cast once: autocast would cast them on every pass
            mlp.forward = lambda x, stats=None, mlp=mlp, w1=w1, w3=w3: mlp.w2(swiglu_bf16(x, w1, w3))


@triton.jit
def _round_bf16(v):
    """float32 rounded to the nearest bf16 (ties to even) and back, in integer arithmetic: a `.to(bf16).to(float32)` pair is simplified away, and the products and sum
    of the rotary embedding are then contracted into fused multiply-adds with one rounding where the eager version rounds three times."""
    b = v.to(tl.int32, bitcast=True)
    return ((b + 0x7FFF + ((b >> 16) & 1)) & (-65536)).to(tl.float32, bitcast=True)


@triton.jit
def _rope_bf16(x, cos, sin, out, heads, seq, sb, sh, st, cs, BLOCK_H: tl.constexpr, HALF: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)  # one token, all its heads: a program of a few hundred elements, where one head's 32 left most of the memory system idle
    t = pid % seq
    b = pid // seq
    hh = tl.arange(0, BLOCK_H)[:, None]
    cols = tl.arange(0, HALF)[None, :]
    mask = (hh < heads) & (cols < HALF)
    src = x + b * sb + t * st + hh * sh + cols
    x1 = tl.load(src, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(src + HALF, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(cos + t * cs + cols).to(tl.bfloat16).to(tl.float32)  # the tables rounded to bf16 as `type_as(x)` does
    c2 = tl.load(cos + t * cs + HALF + cols).to(tl.bfloat16).to(tl.float32)
    s1 = tl.load(sin + t * cs + cols).to(tl.bfloat16).to(tl.float32)
    s2 = tl.load(sin + t * cs + HALF + cols).to(tl.bfloat16).to(tl.float32)
    # x * cos + rotate_half(x) * sin, rounded to bf16 after each of the three operations as the eager version does (a bf16 product is exact in float32)
    o1 = _round_bf16(_round_bf16(x1 * c1) + _round_bf16((-x2) * s1)).to(tl.bfloat16)
    o2 = _round_bf16(_round_bf16(x2 * c2) + _round_bf16(x1 * s2)).to(tl.bfloat16)
    dst = out + b * sb + t * st + hh * sh + cols  # the input's layout (the attention's transposed view of (B, T, H, D) memory), which flash attention takes without a copy
    tl.store(dst, o1, mask=mask)
    tl.store(dst + HALF, o2, mask=mask)


def rope_bf16(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`model.apply_rope` for a bf16 `x` (B, H, T, head_dim) in any layout, in one pass; bit-identical to the eager version. Anything else goes to it."""
    b, h, t, d = x.shape
    if x.dtype != torch.bfloat16 or d & (d - 1) or d < 16 or cos.stride(-1) != 1 or cos.stride() != sin.stride():
        return _eager_rope(x, cos, sin)
    out = torch.empty_like(x)  # keeps the strides of a dense input
    if out.stride() != x.stride():
        return _eager_rope(x, cos, sin)
    _rope_bf16[(b * t,)](x, cos, sin, out, h, t, x.stride(0), x.stride(1), x.stride(2), cos.stride(0), BLOCK_H=triton.next_power_of_2(h), HALF=d // 2)
    return out



@contextmanager
def fused_rope(enabled: bool = True):
    """Run `model.apply_rope` as `rope_bf16` inside the block (scoring only: training and generation keep the eager function)."""
    import model

    if not enabled:
        yield
        return
    model.apply_rope = rope_bf16
    try:
        yield
    finally:
        model.apply_rope = _eager_rope


@triton.jit
def _swiglu(x, w1, w3, out, M, N, K, sx, sw, so, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)  # the hidden tiles run fastest: the programs that read one tile of x run together, so x streams through once and the weights (small) stay in L2
    pid_m = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < M
    cmask = cols < N
    gate = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    up = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k0 in range(0, K, BLOCK_K):  # two matmuls over the same rows of x: the gate and the up projection, side by side
        ks = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(x + rows[:, None].to(tl.int64) * sx + ks[None, :], mask=rmask[:, None] & (ks[None, :] < K), other=0.0)
        wmask = cmask[None, :] & (ks[:, None] < K)
        gate = tl.dot(a, tl.load(w1 + cols[None, :].to(tl.int64) * sw + ks[:, None], mask=wmask, other=0.0), gate)
        up = tl.dot(a, tl.load(w3 + cols[None, :].to(tl.int64) * sw + ks[:, None], mask=wmask, other=0.0), up)
    g = _round_bf16(gate)  # each matmul's bf16 output, then `silu(gate) * up` rounded after each step as the eager network does
    g = _round_bf16(g / (1.0 + tl.exp(-g)))
    y = _round_bf16(g * _round_bf16(up))
    tl.store(out + rows[:, None].to(tl.int64) * so + cols[None, :], y.to(tl.bfloat16), mask=rmask[:, None] & cmask[None, :])


def swiglu_bf16(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """`silu(x @ w1.T) * (x @ w3.T)` for bf16 `x` (..., dim) and weights (hidden, dim), in one kernel: the two (tokens, hidden) intermediates are never written. The same bf16 values as the two matmuls and the product where cuBLAS accumulates the way
    the kernel does (a hidden size that is a multiple of 32 and dim >= 64: all the real models); on a tiny `dim` or an odd hidden size the summation order differs, and the kernel is the closer to float32. About 1.4-2.4x faster than them at the model shapes. The tiles were tuned on an RTX 5070 Ti over dim 64-640."""
    shape = x.shape
    x = x.reshape(-1, shape[-1]).contiguous()
    out = torch.empty(len(x), w1.shape[0], device=x.device, dtype=torch.bfloat16)
    _swiglu[(triton.cdiv(w1.shape[0], 32), triton.cdiv(len(x), 128))](x, w1, w3, out, len(x), w1.shape[0], x.shape[1], x.stride(0), w1.stride(0), out.stride(0), BLOCK_M=128, BLOCK_N=32, BLOCK_K=32, num_warps=4, num_stages=2)
    return out.reshape(*shape[:-1], -1)
