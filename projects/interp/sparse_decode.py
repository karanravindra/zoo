"""Triton kernels for the decoder of a TopK cross-layer transcoder: `sparse_decode(vals, idx, W)[n] = sum_j vals[n, j] * W[idx[n, j]]`, with its backward pass.

It is `F.embedding_bag(idx, W, per_sample_weights=vals, mode="sum")` and replaces it on CUDA (`CLT.sparse_sum`). The decoder table is large (F x D fp32, 151 MB at F = 4096 and D = 9216) and does not fit in L2 (48 MB on an RTX 5070 Ti), so
embedding_bag, which walks the tokens in order and reads k whole rows of W for each, is bound by HBM (about 0.6 TB/s of gathered rows at the big tables). Every kernel here makes a slice of D (256 columns) its outermost loop: the (F x 256) slice of W,
or the (N x 256) slice of the gradient, stays in L2 while all the tokens are processed against it, and the gathers run at the L2 bandwidth (3.4 TB/s measured on this GPU; the kernels reach 3.0-3.3). At N = 8160, k = 32, F = 4096 that is 2x (D = 768) to 3.6x (D = 9216) faster than embedding_bag forward and 3x to 8x backward.

    forward   out[n, slice] = sum_j vals[n, j] * W[idx[n, j], slice]       one program per (slice, tokens), rows gathered as they are loaded, accumulated in fp32 (a pair with vals == 0 loads nothing)
    backward  the (token, feature) pairs are sorted by feature once (a stable sort of int16 keys), so a feature's pairs are one segment of the sorted array. One program per (slice, chunk of a feature's pairs) reads W[f, slice] once and loops
              over the pairs, loading the gradient row g[n, slice] of each: it sums vals * g into dW[f, slice] (a plain store: no atomics, so the result is bit-for-bit deterministic) and, from the same loaded row, dots g with W[f, slice]
              for the pair's dvals (partial sums over the slices, added up and put back in token order by a second kernel). One pass over the gradient gives both gradients.
              A feature with more than 256 pairs (the last entry of `TILES["bwd"]`; a busy feature of a trained model is active on most tokens) is split into chunks run by different programs, so no program serialises a long segment; the extra chunks' partial rows go to a
              small workspace and a finishing kernel adds them to the row in a fixed order. Where the extra chunks are is worked out on the device by a one-program kernel: nothing syncs with the host.

`sparse_decode` is differentiable in `vals` and `W` (not `idx`). `vals` may be bf16 or fp32 (it is cast to the table's dtype, and its gradient comes back in its own dtype); the table has to be an fp32 CUDA tensor for the kernels, anything else
(the CPU, MPS, no Triton) takes `sparse_decode_reference`. The indices of a row are expected to be distinct (they come from top-k) but nothing relies on it, and out-of-range indices are not checked.
Options, all off by default (the default numerics are fp32 everywhere): `gather_bf16` gathers the forward's rows from a bf16 copy of W (half the L2 traffic; the rows are rounded to bf16, accumulation stays fp32); `grad_bf16` gathers the backward's
gradient rows from a bf16 copy of g; `skip_zero_grad` does not compute dvals where vals == 0 (they come back 0), which is exact for a ReLU code (the gradient of an entry that is 0 never reaches anything), and leaves those pairs out of the backward
(dW is the same up to the order of its sums): the AuxK code (top-k_aux of a masked ReLU, mostly zeros) is the case for it."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # no Triton (macOS, CPU-only installs): everything falls back to embedding_bag
    HAVE_TRITON = False

# (tokens, columns, warps) of the forward's tile and (pairs, columns, warps, chunk) of the backward's; the columns are the slice of D that is the outermost loop (the slice of W, F x columns x 4 bytes, and of the gradient,
# N x columns x 4 bytes, have to fit in L2 together with what streams through). From a sweep on an RTX 5070 Ti: every shape within a few percent of the L2 limit, so the choice is not delicate.
TILES = {"fwd": (2, 256, 1), "bwd": (4, 256, 1, 256)}


def sparse_decode_reference(vals: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_j vals[n, j] * w[idx[n, j]] -> (N, D): the embedding_bag that `sparse_decode` replaces (vals (N, k), idx (N, k) int64, w (F, D))."""
    return F.embedding_bag(idx, w, per_sample_weights=vals.to(w.dtype), mode="sum")


if HAVE_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _fwd_kernel(vals, idx, w, out, N, D, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, UNROLL: tl.constexpr):
        """out[n, cols] = sum_j vals[n, j] * W[idx[n, j], cols] for a block of tokens and a slice of columns, W in fp32 or bf16 (widened as it is loaded). The slice is the slow launch axis, so the programs running together
        share one slice of W in L2. A pair with a zero value (the top-k of a code with fewer than k positive entries) loads nothing."""
        pid = tl.program_id(0)
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid_d = pid // n_blocks
        rows = (pid % n_blocks) * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        rmask = rows < N
        cmask = cols < D
        base = rows.to(tl.int64) * K
        acc = tl.zeros([BLOCK_N, BLOCK_D], tl.float32)
        for j0 in range(0, K, UNROLL):
            for u in tl.static_range(UNROLL):
                f = tl.load(idx + base + j0 + u, mask=rmask, other=0).to(tl.int64)
                v = tl.load(vals + base + j0 + u, mask=rmask, other=0.0)
                row = tl.load(w + f[:, None] * D + cols[None, :], mask=(rmask & (v != 0.0))[:, None] & cmask[None, :], other=0.0)
                acc += v[:, None] * row.to(tl.float32)
        tl.store(out + rows[:, None].to(tl.int64) * D + cols[None, :], acc, mask=rmask[:, None] & cmask[None, :])

    @triton.jit(do_not_specialize=["F"])
    def _plan_kernel(seg, xend, F, CH: tl.constexpr, BLOCK: tl.constexpr):
        """The extra chunks of the long features: feature f has x[f] = max(0, ceil(len / CH) - 1) of them (its first CH pairs are chunk 0, run with the feature's own row). `xend` is the inclusive cumsum of x, so extra chunk e belongs
        to the first feature with xend > e, and `xend[F - 1]` is the number of extra chunks. One program."""
        carry = tl.zeros([], tl.int32)
        for f0 in range(0, F, BLOCK):
            fs = f0 + tl.arange(0, BLOCK)
            m = fs < F
            n = tl.load(seg + fs + 1, mask=m, other=0) - tl.load(seg + fs, mask=m, other=0)
            x = tl.where(m, tl.maximum((n + CH - 1) // CH - 1, 0), 0)
            tl.store(xend + fs, tl.cumsum(x, axis=0) + carry, mask=m)
            carry += tl.sum(x, axis=0)

    @triton.jit(do_not_specialize=["NK", "F"])
    def _keys_kernel(idx, vals, keys, NK, F, SKIP0: tl.constexpr, BLOCK: tl.constexpr):
        """keys[p] = idx[p] as a narrow integer (what the sort sees), or F, past every feature, for a pair with vals == 0 when SKIP0: such pairs sort to the end and no program reads them."""
        ps = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = ps < NK
        key = tl.load(idx + ps, mask=m, other=0).to(tl.int32)
        if SKIP0:
            key = tl.where(tl.load(vals + ps, mask=m, other=0.0) != 0.0, key, F)
        tl.store(keys + ps, key.to(keys.dtype.element_ty), mask=m)

    @triton.jit
    def _owner(xend, e, F, LOG2F: tl.constexpr):
        """The feature that owns extra chunk e: the first with xend > e."""
        lo = tl.zeros([], tl.int32)
        hi = tl.zeros([], tl.int32) + F
        for _ in range(LOG2F):
            mid = (lo + hi) // 2
            right = tl.load(xend + tl.minimum(mid, F - 1)) <= e
            lo = tl.where((lo < hi) & right, mid + 1, lo)
            hi = tl.where((lo < hi) & ~right, mid, hi)
        return tl.minimum(lo, F - 1)

    @triton.jit(do_not_specialize=["NK", "F", "E_MAX"])
    def _bwd_kernel(g, w, vals, perm, seg, xend, dw, ws, dvp, D, NK, F, E_MAX, K: tl.constexpr, CH: tl.constexpr, LOG2F: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_D: tl.constexpr,
                    HAS_DV: tl.constexpr, HAS_DW: tl.constexpr, DIRECT: tl.constexpr):
        """One program per (slice of columns, chunk of a feature's pairs), the slice being the slow launch axis: the programs running together read one slice of the gradient g (N x BLOCK_D) and of W from L2.
        Items 0..F-1 of a slice are the features' first chunks (pairs seg[f] .. seg[f] + CH), items F.. are the extra chunks of the long features (`_plan_kernel`).
        For its pairs p (sorted by feature, `perm[p]` = the pair's slot n * K + j in the unsorted layout) it loads the gradient row g[n] and computes
          dW[f] += vals[slot] * g[n]                  summed in registers and stored once (a first chunk to dW, an extra chunk to the workspace, which `_finish_dw` adds to dW in order)
          dvals[slot] = g[n] . W[f]                   over this slice only: written to dvp[slice, p] (DIRECT, with a single slice: straight to the unsorted slot), `_finish_dv` adds the slices and unsorts."""
        pid = tl.program_id(0)
        items = F + E_MAX
        s = pid // items
        item = pid % items
        f = tl.minimum(item, F - 1)
        e = tl.zeros([], tl.int32)
        c = tl.zeros([], tl.int32)
        live = item < F + tl.load(xend + F - 1)
        if item >= F:
            e = item - F
            f = _owner(xend, e, F, LOG2F)
            c = e - tl.load(xend + f - 1, mask=f > 0, other=0) + 1
        if live:
            start = tl.load(seg + f) + c * CH
            end = tl.minimum(tl.load(seg + f + 1), start + CH)
            cols = s * BLOCK_D + tl.arange(0, BLOCK_D)
            cmask = cols < D
            if HAS_DV:
                wrow = tl.load(w + f.to(tl.int64) * D + cols, mask=cmask, other=0.0)
            acc = tl.zeros([BLOCK_P, BLOCK_D], tl.float32)
            for p0 in range(start, end, BLOCK_P):
                ps = p0 + tl.arange(0, BLOCK_P)
                pm = ps < end
                slot = tl.load(perm + ps, mask=pm, other=0).to(tl.int32)
                gt = tl.load(g + (slot // K).to(tl.int64)[:, None] * D + cols[None, :], mask=pm[:, None] & cmask[None, :], other=0.0).to(tl.float32)
                if HAS_DW:
                    acc += tl.load(vals + slot, mask=pm, other=0.0)[:, None] * gt
                if HAS_DV:
                    dv = tl.sum(gt * wrow[None, :], axis=1)
                    if DIRECT:
                        tl.store(dvp + slot, dv, mask=pm)
                    else:
                        tl.store(dvp + s.to(tl.int64) * NK + ps, dv, mask=pm)
            if HAS_DW:
                row = tl.sum(acc, axis=0)
                if c == 0:
                    tl.store(dw + f.to(tl.int64) * D + cols, row, mask=cmask)
                else:
                    tl.store(ws + e.to(tl.int64) * D + cols, row, mask=cmask)

    @triton.jit(do_not_specialize=["F", "E_MAX"])
    def _finish_dw(dw, ws, xend, D, F, E_MAX, LOG2F: tl.constexpr, BLOCK_D: tl.constexpr):
        """dW[f] += the workspace rows of f's extra chunks, summed in chunk order. One program per (slice, extra chunk); the first extra chunk of a feature does the work."""
        pid = tl.program_id(0)
        s = pid // E_MAX
        e = pid % E_MAX
        if e < tl.load(xend + F - 1):
            f = _owner(xend, e, F, LOG2F)
            if e == tl.load(xend + f - 1, mask=f > 0, other=0):
                cols = s * BLOCK_D + tl.arange(0, BLOCK_D)
                cmask = cols < D
                acc = tl.zeros([BLOCK_D], tl.float32)
                for e2 in range(e, tl.load(xend + f)):
                    acc += tl.load(ws + e2.to(tl.int64) * D + cols, mask=cmask, other=0.0)
                row = f.to(tl.int64) * D + cols
                tl.store(dw + row, tl.load(dw + row, mask=cmask, other=0.0) + acc, mask=cmask)

    @triton.jit(do_not_specialize=["NK", "S", "F"])
    def _finish_dv(dvp, perm, seg, dvals, NK, S, F, BLOCK: tl.constexpr):
        """dvals[perm[p]] = sum over the slices of dvp[slice, p], and 0 for the pairs past the last feature's segment (the zero-valued pairs when skipping them)."""
        ps = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = ps < NK
        live = m & (ps < tl.load(seg + F))
        acc = tl.zeros([BLOCK], tl.float32)
        for s in range(S):
            acc += tl.load(dvp + s.to(tl.int64) * NK + ps, mask=live, other=0.0)
        tl.store(dvals + tl.load(perm + ps, mask=m, other=0), acc, mask=m)


_ARANGE: dict = {}


def _keys_arange(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (n, dtype, device)
    if key not in _ARANGE:
        _ARANGE[key] = torch.arange(n, dtype=dtype, device=device)
    return _ARANGE[key]


def _sort_pairs(idx: torch.Tensor, vals: torch.Tensor, n_features: int, skip_zero: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(perm, seg): the slots n * K + j sorted by feature (stable, so each feature's slots are in token order) and the start of each feature's segment in that order (F + 1 entries; `seg[F]` is where the pairs
    left out by `skip_zero` start, after the last feature's)."""
    dtype = torch.int16 if n_features < 2**15 - 1 else torch.int32  # fewer bits to sort: 2.5x faster than int64 keys
    keys = torch.empty(idx.numel(), device=idx.device, dtype=dtype)
    _keys_kernel[(triton.cdiv(idx.numel(), 1024),)](idx, vals, keys, idx.numel(), n_features, SKIP0=skip_zero, BLOCK=1024, num_warps=4)
    keys, perm = torch.sort(keys, stable=True)
    seg = torch.searchsorted(keys, _keys_arange(n_features + 1, dtype, idx.device), out_int32=True)
    return perm, seg


def _launch_forward(vals: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, tile: tuple | None = None) -> torch.Tensor:
    """(N, D) fp32 output for contiguous vals (N, k) fp32, idx (N, k) and the table w (F, D), fp32 or bf16."""
    n, k = idx.shape
    d = w.shape[1]
    out = torch.empty(n, d, device=w.device, dtype=torch.float32)
    if n == 0 or d == 0:
        return out
    block_n, block_d, warps = tile or TILES["fwd"]
    block_d = min(block_d, max(triton.next_power_of_2(d), 16))
    unroll = next(u for u in (8, 4, 2, 1) if k % u == 0)
    _fwd_kernel[(triton.cdiv(n, block_n) * triton.cdiv(d, block_d),)](vals, idx, w, out, n, d, K=k, BLOCK_N=block_n, BLOCK_D=block_d, UNROLL=unroll, num_warps=warps)
    return out


def _launch_backward(g: torch.Tensor, vals: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, need_dvals: bool, need_dw: bool, tile: tuple | None = None, skip_zero: bool = False):
    """(dvals (N, k) fp32 or None, dW (F, D) fp32 or None) for the upstream gradient g (N, D), fp32 or bf16, contiguous."""
    n, k = idx.shape
    nf, d = w.shape
    nk = n * k
    block_p, block_d, warps, ch = tile or TILES["bwd"]
    block_d = min(block_d, max(triton.next_power_of_2(d), 16))
    slices = triton.cdiv(d, block_d)
    dvals = (torch.zeros if skip_zero else torch.empty)(n, k, device=w.device, dtype=torch.float32) if need_dvals else None  # skipped pairs keep their 0
    dw = torch.empty_like(w) if need_dw else None
    if nk == 0 or d == 0:
        return dvals, (dw.zero_() if need_dw else None)
    perm, seg = _sort_pairs(idx, vals, nf, skip_zero)
    e_max = nk // ch  # an upper bound on the number of extra chunks (each takes ch of the pairs)
    xend = torch.empty(nf, device=w.device, dtype=torch.int32)
    _plan_kernel[(1,)](seg, xend, nf, CH=ch, BLOCK=min(4096, triton.next_power_of_2(nf)), num_warps=4)
    ws = torch.empty(max(e_max, 1), d, device=w.device, dtype=torch.float32) if need_dw else w
    direct = slices == 1
    dvp = dvals if direct else (torch.empty(slices, nk, device=w.device, dtype=torch.float32) if need_dvals else w)
    log2f = max(1, nf.bit_length())
    _bwd_kernel[(slices * (nf + e_max),)](g, w, vals, perm, seg, xend, dw if need_dw else w, ws, dvp, d, nk, nf, e_max, K=k, CH=ch, LOG2F=log2f, BLOCK_P=block_p, BLOCK_D=block_d,
                                          HAS_DV=need_dvals, HAS_DW=need_dw, DIRECT=direct, num_warps=warps)
    if need_dw and e_max > 0:
        _finish_dw[(slices * e_max,)](dw, ws, xend, d, nf, e_max, LOG2F=log2f, BLOCK_D=block_d, num_warps=1)
    if need_dvals and not direct:
        _finish_dv[(triton.cdiv(nk, 1024),)](dvp, perm, seg, dvals, nk, slices, nf, BLOCK=1024, num_warps=4)
    return dvals, dw


class _SparseDecode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vals: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gather_bf16: bool, grad_bf16: bool, skip_zero_grad: bool) -> torch.Tensor:
        vals, idx, w = vals.contiguous(), idx.contiguous(), w.contiguous()
        with torch.cuda.device(w.device):
            out = _launch_forward(vals, idx, w.to(torch.bfloat16) if gather_bf16 else w)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(vals, idx, w)
            ctx.flags = (grad_bf16, skip_zero_grad)
        return out

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        vals, idx, w = ctx.saved_tensors
        grad_bf16, skip_zero_grad = ctx.flags
        need_v, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        with torch.cuda.device(w.device):
            g = g.contiguous()
            dvals, dw = _launch_backward(g.to(torch.bfloat16) if grad_bf16 else g, vals, idx, w, need_v, need_w, skip_zero=skip_zero_grad)
        return dvals, None, dw, None, None, None


def sparse_decode(vals: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, *, gather_bf16: bool = False, grad_bf16: bool = False, skip_zero_grad: bool = False) -> torch.Tensor:
    """out[n] = sum_j vals[n, j] * w[idx[n, j]] -> (N, D), differentiable in `vals` (N, k), fp32 or bf16, and `w` (F, D) fp32; `idx` (N, k) integer, not differentiated. A Triton kernel for a CUDA fp32 table, else
    `sparse_decode_reference`. The output and the gradient of w are fp32, the gradient of vals is in vals' dtype. The flags (all off by default) are described at the top of the file."""
    if vals.shape != idx.shape or idx.dim() != 2 or w.dim() != 2:
        raise ValueError(f"sparse_decode wants vals and idx (N, k) and w (F, D), got {tuple(vals.shape)}, {tuple(idx.shape)}, {tuple(w.shape)}")
    if not (HAVE_TRITON and w.is_cuda and vals.is_cuda and idx.is_cuda and w.dtype == torch.float32):
        return sparse_decode_reference(vals, idx, w)
    return _SparseDecode.apply(vals.to(w.dtype), idx, w, gather_bf16, grad_bf16, skip_zero_grad)
