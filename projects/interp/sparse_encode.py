"""A TopK encoder whose backward pass is sparse: `topk_encode` is `relu(h @ W + b).topk(k)` (plus an AuxK top-k over the dead features) as one autograd
function that never returns, nor saves, the dense (N, F) pre-activations.

    pre = h @ W + b                                  (N, F)   one dense GEMM, left to torch.matmul (so autocast and the TF32 setting apply)
    r = relu(pre)
    vals, idx = r.topk(k)                            (N, k)   unordered
    aux_vals, aux_idx = r.masked_fill(~dead, 0).topk(k_aux)     (N, k_aux), only when `dead` is given and k_aux > 0, else (N, 0)

With autograd on, the gradient that reaches `pre` has at most k (+ k_aux) non-zeros per row of F, so autograd's dense backward (scatter into zeros (N, F), the
ReLU mask, `h.T @ g`, a column sum) does O(N F d) work for an answer that has O(N (k + k_aux) d) in it. Here:

    forward   mm = torch.matmul(h, W)                     the GEMM (autocast and the TF32 setting apply as to `h @ W`)
              one Triton kernel per row: + b, ReLU, the k largest (and the k_aux largest among the dead features) by a bit-wise bisection on the
              float's integer key; the selected columns are read out by rank, so the outputs are k contiguous stores. About 3-4x faster than
              `torch.topk` (bias and ReLU included), with the same selection. Rows up to F = 16384 (`MAX_SELECT_F`); wider ones use torch ops.
    backward  dW[:, f] = sum over the (token, slot) pairs that selected feature f of g * h[token]. The pairs of the k-set are sorted by feature (a stable
              radix sort of int16 keys) and one Triton program per (feature chunk, d tile) sums its rows in registers and writes each output once: no
              atomics, so the result is deterministic. A feature that was chosen by many tokens is split into chunks of `CHUNK` pairs (a second tiny kernel
              adds the chunks in a fixed order), so a few dense features do not leave the rest of the GPU waiting.
              The aux set only touches the dead columns, and there it is dense (k_aux of ~n_dead per row), so it is one GEMM over those columns
              (`G_dead.T @ h`, n_dead instead of F) that the main kernel adds into the dead features' columns.
              db is the column sum of the gradient, taken in the same kernel; dh (only if h requires grad) is an `embedding_bag` over W.T.
              The sparse kernels cost about N k d bytes of gathers whatever F is, so for F <= `DENSE_BACKWARD_RATIO` * k (F = 512 at k = 32) a dense
              (N, F) gradient, one scatter and one GEMM, is as fast or faster and is used instead (same results, to rounding).

dtype rule. `h @ W` goes through `torch.matmul`, so under autocast it is bf16 even though W stays fp32, and `pre` has the dtype of `matmul(h, W) + b`
(`torch.result_type`): fp32 under autocast (a bf16 product plus an fp32 bias), the common dtype otherwise. `vals` and `aux_vals` have that dtype and
the same values as the dense reference (the same GEMM call, the bias added in fp32 and rounded to it). The backward runs in fp32 whatever autocast says:
`h` is read in its own dtype, the gradients accumulate in fp32 (the aux and dense-path GEMMs follow the global TF32 setting), and are returned as `dW`
in W.dtype, `db` in b.dtype, `dh` in h.dtype. So under autocast the weight gradient is more accurate than the reference's, whose backward GEMM would
run in bf16.

Ties: among equal values the lowest feature index is taken (`torch.topk` picks arbitrarily). Zeros, which a ReLU makes common, are interchangeable (their
gradient is zero). A NaN counts as the largest value, as in `torch.topk`.

Other contracts: first-order gradients only (`once_differentiable`); `topk_encode` is a `torch.compiler.disable`d function (a graph break inside a compiled
module); the outputs are unordered, so a loss has to treat the k slots alike (sums, or weights gathered at `idx`); pass `n_dead` to skip a device sync.

Without CUDA or Triton, `topk_encode` is `topk_encode_reference` (dense autograd ops).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # CPU-only environments: everything falls back to the reference
    HAS_TRITON = False

CHUNK = 256  # pairs per work item of the sparse weight-gradient kernel: a feature with more pairs is split into chunks of this many
MAX_SELECT_F = 16384  # the select kernel keeps a whole row in registers; wider rows use torch ops
_BLOCK_P, _BLOCK_D, _DW_WARPS = 8, 128, 2  # the weight-gradient kernel's rows per step, d tile, warps
DENSE_BACKWARD_RATIO = 24  # F <= DENSE_BACKWARD_RATIO * k: the weight gradient goes through a dense (N, F) matrix, which is as fast there (0 disables it)


def topk_encode_reference(h, W, b, k, dead=None, k_aux=0):
    """What `topk_encode` computes, with plain dense autograd ops: (vals, idx, aux_vals, aux_idx)."""
    r = F.relu(h @ W + b)
    vals, idx = r.topk(k, dim=-1, sorted=False)
    if dead is not None and k_aux > 0:
        aux_vals, aux_idx = r.masked_fill(~dead, 0).topk(min(k_aux, r.shape[-1]), dim=-1, sorted=False)
    else:
        aux_vals, aux_idx = vals.new_empty(len(vals), 0), idx.new_empty(len(idx), 0)
    return vals, idx, aux_vals, aux_idx


if HAS_TRITON:
    _TL_DTYPE = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}

    @triton.jit
    def _topk_compact(key, cols, k, vals_ptr, idx_ptr, OUT: tl.constexpr, BLOCK: tl.constexpr, KB: tl.constexpr, LOG: tl.constexpr, REMAP: tl.constexpr):
        """The k largest of `key` (int32 bit patterns of non-negative floats, -1 for padding) stored as float values and int64 column indices, in index
        order. The k-th largest key is found bit by bit (the bits of a non-negative float order like the float), stopping as soon as exactly k keys are
        >= the candidate; ties at the threshold go to the lowest indices. The selected columns are then looked up by rank (a binary search over the
        running count of selected columns), so the stores are k contiguous elements, not a scatter from every column (which costs a pointer per column).
        With REMAP, `cols` holds the feature index of each position of `key` (the stored index is cols[position]), else the position is the feature."""
        t = tl.zeros([], tl.int32)
        cnt = tl.sum((key >= 0).to(tl.int32), axis=0)
        npos = tl.sum((key > 0).to(tl.int32), axis=0)
        bit = tl.where(npos > k, 30, -1)  # no more than k positives: the threshold is 0, so every positive and some zeros
        while (bit >= 0) & (cnt != k):
            cand = t | (1 << bit)
            c = tl.sum((key >= cand).to(tl.int32), axis=0)
            ok = c >= k
            t = tl.where(ok, cand, t)
            cnt = tl.where(ok, c, cnt)
            bit -= 1
        gt = key > t
        need = k - tl.sum(gt.to(tl.int32), axis=0)
        eq = key == t
        sel = gt | (eq & (tl.cumsum(eq.to(tl.int32), axis=0) <= need))
        count = tl.cumsum(sel.to(tl.int32), axis=0)  # selected columns up to and including each column
        j = tl.arange(0, KB)
        lo = tl.zeros([KB], tl.int32)
        hi = tl.zeros([KB], tl.int32) + (BLOCK - 1)
        for _ in range(LOG):  # the first column whose count reaches j + 1 is the j-th selected one
            mid = (lo + hi) // 2
            right = tl.gather(count, mid, 0) < j + 1
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(right, hi, mid)
        m = j < k
        tl.store(vals_ptr + j, tl.gather(key, lo, 0).to(tl.float32, bitcast=True).to(OUT), mask=m)
        if REMAP:
            tl.store(idx_ptr + j, tl.gather(cols, lo, 0).to(tl.int64), mask=m)
        else:
            tl.store(idx_ptr + j, lo.to(tl.int64), mask=m)

    @triton.jit
    def _aux_plan_kernel(dead_ptr, cand_ptr, rank_ptr, F, D, WIDTH, BLOCK_F: tl.constexpr):
        """One program over the features. rank[f] = position of dead feature f among the dead features (-1 if alive). cand[0:WIDTH] = the aux candidates:
        the D dead features in index order, then, if WIDTH > D, the first WIDTH - D alive ones (they pad the aux set with zeros, as the dense reference
        does when fewer than k_aux features are positive)."""
        f = tl.arange(0, BLOCK_F)
        inb = f < F
        dd = (tl.load(dead_ptr + f, mask=inb, other=0) != 0).to(tl.int32)
        alive = tl.where(inb, 1 - dd, 0)
        dead_rank = tl.cumsum(dd, axis=0) - 1
        pos = tl.where(dd != 0, dead_rank, D + tl.cumsum(alive, axis=0) - 1)
        tl.store(rank_ptr + f, tl.where(dd != 0, dead_rank, -1), mask=inb)
        tl.store(cand_ptr + pos, f, mask=inb & (pos < WIDTH))

    @triton.jit
    def _select_kernel(mm_ptr, bias_ptr, cand_ptr, vals_ptr, idx_ptr, avals_ptr, aidx_ptr, F, mm_stride, K, KA, D, WIDTH,
                       OUT: tl.constexpr, LOW: tl.constexpr, BLOCK: tl.constexpr, KB: tl.constexpr, LOG: tl.constexpr,
                       HAS_AUX: tl.constexpr, BLOCK_A: tl.constexpr, KBA: tl.constexpr, LOGA: tl.constexpr):
        """One program per row: x = relu(mm[row] + b) (rounded to OUT first, as the dense op would), its top K, and, among the aux candidates (the dead
        features, padded with alive ones up to WIDTH), the top KA."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        inb = cols < F
        x = tl.load(mm_ptr + row * mm_stride + cols, mask=inb, other=0.0).to(tl.float32)
        x = x + tl.load(bias_ptr + cols, mask=inb, other=0.0).to(tl.float32)
        if LOW:
            x = x.to(OUT).to(tl.float32)
        x = tl.where(x <= 0.0, 0.0, x)  # ReLU (a NaN stays a NaN, as it does in torch)
        key = tl.where(inb, x.to(tl.int32, bitcast=True), -1)
        _topk_compact(key, cols, K, vals_ptr + row * K, idx_ptr + row * K, OUT, BLOCK, KB, LOG, False)
        if HAS_AUX:
            ja = tl.arange(0, BLOCK_A)
            cand = tl.load(cand_ptr + ja, mask=ja < WIDTH, other=0)
            ckey = tl.where(ja < D, tl.gather(key, cand, 0), tl.where(ja < WIDTH, 0, -1))  # the alive padding is masked to zero
            _topk_compact(ckey, cand, KA, avals_ptr + row * KA, aidx_ptr + row * KA, OUT, BLOCK_A, KBA, LOGA, True)

    @triton.jit
    def _plan_kernel(sk_ptr, start_ptr, ecum_ptr, P, F, CHUNK_SIZE, BLOCK_F: tl.constexpr, ITERS: tl.constexpr):
        """One program over the features: where each feature's run starts in the sorted keys (`start`, F + 1 entries), and how many extra chunks of
        CHUNK_SIZE pairs its run needs beyond the first (`ecum`: their running total, ecum[f + 1] = extras of features 0..f)."""
        f = tl.arange(0, BLOCK_F)
        lo = tl.zeros([BLOCK_F], tl.int32)
        hi = tl.zeros([BLOCK_F], tl.int32) + P
        lo2 = tl.zeros([BLOCK_F], tl.int32)
        hi2 = tl.zeros([BLOCK_F], tl.int32) + P
        for _ in range(ITERS):  # first position of a key >= f, and of a key >= f + 1
            a = lo < hi
            mid = (lo + hi) // 2
            less = tl.load(sk_ptr + mid, mask=a, other=0).to(tl.int32) < f
            lo = tl.where(a & less, mid + 1, lo)
            hi = tl.where(a & ~less, mid, hi)
            a2 = lo2 < hi2
            mid2 = (lo2 + hi2) // 2
            less2 = tl.load(sk_ptr + mid2, mask=a2, other=0).to(tl.int32) < f + 1
            lo2 = tl.where(a2 & less2, mid2 + 1, lo2)
            hi2 = tl.where(a2 & ~less2, mid2, hi2)
        tl.store(start_ptr + f, lo, mask=f <= F)
        count = lo2 - lo
        extra = tl.where(f < F, tl.maximum((count + CHUNK_SIZE - 1) // CHUNK_SIZE - 1, 0), 0)
        tl.store(ecum_ptr + f + 1, tl.cumsum(extra, axis=0), mask=f < F)
        tl.store(ecum_ptr + f, tl.zeros([BLOCK_F], tl.int32), mask=f == 0)

    @triton.jit
    def _dw_kernel(h_ptr, order_ptr, g_ptr, v_ptr, start_ptr, ecum_ptr, rank_ptr, auxt_ptr, dbaux_ptr, dw_ptr, db_ptr, ws_ptr, wsb_ptr,
                   d, F, K, E, n_aux, stride_h, CHUNK_SIZE,
                   BLOCK_P: tl.constexpr, BLOCK_D: tl.constexpr, SEARCH: tl.constexpr, HAS_AUX: tl.constexpr):
        """dW[:, f] = sum over the sorted pairs p of feature f of g[p] * h[token of p] (g zeroed where the ReLU was off), and db[f] = sum of g.
        Program (item, d tile): items 0..E-1 are the extra chunks of heavy features (written to the workspace ws / wsb), items E.. are the first
        chunk of each feature (the whole run for a light one), written to dW and db together with the dead features' share of the aux gradient."""
        pid = tl.program_id(0)
        pd = tl.program_id(1)
        dcols = pd * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = dcols < d
        ar = tl.arange(0, BLOCK_P)
        zero = tl.zeros([], tl.int32)
        f = pid - E
        first = pid >= E
        valid = first
        s = zero
        e = zero
        if first:
            s = tl.load(start_ptr + f)
            e = tl.minimum(tl.load(start_ptr + f + 1), s + CHUNK_SIZE)
        else:
            valid = pid < tl.load(ecum_ptr + F)
            lo = zero
            hi = zero + F
            for _ in range(SEARCH):  # the feature whose extra chunks contain item pid: smallest f with ecum[f + 1] > pid
                a = lo < hi
                mid = (lo + hi) // 2
                right = tl.load(ecum_ptr + mid + 1, mask=a, other=0) <= pid
                lo = tl.where(a & right, mid + 1, lo)
                hi = tl.where(a & ~right, mid, hi)
            f = tl.where(valid, lo, 0)
            j = pid - tl.load(ecum_ptr + f) + 1
            s = tl.load(start_ptr + f) + j * CHUNK_SIZE
            e = tl.where(valid, tl.minimum(tl.load(start_ptr + f + 1), s + CHUNK_SIZE), s)
        acc = tl.zeros([BLOCK_P, BLOCK_D], tl.float32)
        gacc = tl.zeros([BLOCK_P], tl.float32)
        for p0 in range(s, e, BLOCK_P):
            offs = p0 + ar
            pm = offs < e
            pair = tl.load(order_ptr + offs, mask=pm, other=0).to(tl.int32)
            g = tl.load(g_ptr + pair, mask=pm, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + pair, mask=pm, other=0.0).to(tl.float32)
            g = tl.where(v > 0.0, g, 0.0)
            rows = tl.load(h_ptr + (pair // K).to(tl.int64)[:, None] * stride_h + dcols[None, :], mask=pm[:, None] & dmask[None, :], other=0.0)
            acc += rows.to(tl.float32) * g[:, None]
            gacc += g
        out = tl.sum(acc, axis=0)
        gsum = tl.sum(gacc, axis=0)
        if valid:
            if first:
                if HAS_AUX:
                    r = tl.load(rank_ptr + f)
                    use = (r >= 0) & (r < n_aux)
                    rr = tl.maximum(r, 0).to(tl.int64)
                    out += tl.load(auxt_ptr + rr * d + dcols, mask=dmask & use, other=0.0)
                    gsum += tl.load(dbaux_ptr + rr, mask=use, other=0.0)
                tl.store(dw_ptr + dcols.to(tl.int64) * F + f, out, mask=dmask)
                if pd == 0:
                    tl.store(db_ptr + f, gsum)
            else:
                tl.store(ws_ptr + pid.to(tl.int64) * d + dcols, out, mask=dmask)
                if pd == 0:
                    tl.store(wsb_ptr + pid, gsum)

    @triton.jit
    def _combine_kernel(ecum_ptr, ws_ptr, wsb_ptr, dw_ptr, db_ptr, d, F, BLOCK_D: tl.constexpr):
        """Adds the extra chunks of a heavy feature (in chunk order, so the sum is the same every run) to its column of dW and its entry of db."""
        f = tl.program_id(0)
        pd = tl.program_id(1)
        lo = tl.load(ecum_ptr + f)
        hi = tl.load(ecum_ptr + f + 1)
        if hi > lo:
            dcols = pd * BLOCK_D + tl.arange(0, BLOCK_D)
            dmask = dcols < d
            col = dw_ptr + dcols.to(tl.int64) * F + f
            acc = tl.load(col, mask=dmask, other=0.0)
            gs = tl.load(db_ptr + f)
            for j in range(lo, hi):
                acc += tl.load(ws_ptr + j.to(tl.int64) * d + dcols, mask=dmask, other=0.0)
                gs += tl.load(wsb_ptr + j)
            tl.store(col, acc, mask=dmask)
            if pd == 0:
                tl.store(db_ptr + f, gs)

    @triton.jit
    def _aux_fill_kernel(aidx_ptr, av_ptr, ga_ptr, rank_ptr, gd_ptr, KA, ld, n_aux, BLOCK_K: tl.constexpr):
        """Gd[row, rank of feature] = g for the aux entries that were positive (the others stay zero): the aux gradient restricted to the dead columns."""
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BLOCK_K)
        m = j < KA
        f = tl.load(aidx_ptr + row * KA + j, mask=m, other=0)
        v = tl.load(av_ptr + row * KA + j, mask=m, other=0.0).to(tl.float32)
        g = tl.load(ga_ptr + row * KA + j, mask=m, other=0.0).to(tl.float32)
        r = tl.load(rank_ptr + f, mask=m, other=-1)
        tl.store(gd_ptr + row * ld + r, g, mask=m & (v > 0.0) & (r >= 0) & (r < n_aux))


def _select_torch(mm, b, k, dead, k_aux):
    """`_select` with torch ops (CPU, no Triton, or rows too wide for the kernel); no dead-feature rank."""
    r = F.relu(mm + b)
    vals, idx = r.topk(k, dim=-1, sorted=False)
    if dead is not None and k_aux > 0:
        avals, aidx = r.masked_fill(~dead, 0).topk(min(k_aux, r.shape[-1]), dim=-1, sorted=False)
    else:
        avals, aidx = vals.new_empty(len(vals), 0), idx.new_empty(len(idx), 0)
    return vals, idx, avals, aidx, None


def _select_warps(block: int, has_aux: bool) -> int:
    """Warps per row, from a sweep at N = 8160: one for rows up to 512 (more only adds reduction latency), four up to 4096 (fewer spill: 255 registers),
    and above that four, or eight when there is an aux set (two selections in one program)."""
    return 1 if block <= 512 else 8 if block > 4096 and has_aux else 4


def _select(mm, b, k, dead, k_aux, n_dead=0):
    """(vals, idx, aux_vals, aux_idx, rank) of relu(mm + b), mm (N, F) the product `h @ W` in its own dtype; rank (F,) is each dead feature's position
    among the dead ones (-1 for the others), None when there is no aux set or no kernel."""
    N, Fdim = mm.shape
    pre_dtype = torch.result_type(mm, b)
    if not (HAS_TRITON and mm.is_cuda and pre_dtype in _TL_DTYPE and Fdim <= MAX_SELECT_F and N > 0):
        return _select_torch(mm, b, k, dead, k_aux)
    has_aux = dead is not None and k_aux > 0
    ka = min(k_aux, Fdim) if has_aux else 0
    vals = torch.empty(N, k, device=mm.device, dtype=pre_dtype)
    idx = torch.empty(N, k, device=mm.device, dtype=torch.int64)
    avals = torch.empty(N, ka, device=mm.device, dtype=pre_dtype)
    aidx = torch.empty(N, ka, device=mm.device, dtype=torch.int64)
    block = max(triton.next_power_of_2(Fdim), 16)
    width = max(n_dead, ka) if has_aux else 1
    block_a = max(triton.next_power_of_2(width), 16)
    cand = rank = mm
    if has_aux:
        cand = torch.empty(width, device=mm.device, dtype=torch.int32)
        rank = torch.empty(Fdim, device=mm.device, dtype=torch.int32)
        _aux_plan_kernel[(1,)](dead.view(torch.uint8), cand, rank, Fdim, n_dead, width, BLOCK_F=block, num_warps=4 if block <= 4096 else 8)
    warps = _select_warps(block, has_aux)
    mm = mm if mm.stride(1) == 1 else mm.contiguous()
    _select_kernel[(N,)](
        mm, b, cand, vals, idx, avals, aidx, Fdim, mm.stride(0), k, ka, n_dead, width,
        OUT=_TL_DTYPE[pre_dtype], LOW=pre_dtype != torch.float32, BLOCK=block, KB=triton.next_power_of_2(k), LOG=block.bit_length() - 1,
        HAS_AUX=has_aux, BLOCK_A=block_a, KBA=triton.next_power_of_2(max(ka, 1)), LOGA=block_a.bit_length() - 1, num_warps=warps,
    )
    return vals, idx, avals, aidx, rank if has_aux else None


def _weight_grads(h, idx, vals, gvals, aidx, avals, gaux, rank, n_dead, Fdim):
    """(dW (d, F), db (F,)) in fp32 from the sparse gradient: g_pre = scatter(gvals * (vals > 0), idx) + scatter(gaux * (avals > 0), aidx)."""
    N, d = h.shape
    K = idx.shape[1]
    dev = h.device
    has_aux = gaux is not None and avals.shape[1] > 0 and n_dead > 0
    if gvals is None:
        gvals = torch.zeros_like(vals)
    P = N * K
    keys = idx.reshape(-1).to(torch.int16 if Fdim < 2**15 else torch.int32)
    sorted_keys, order = torch.sort(keys, stable=True)
    start = torch.empty(Fdim + 1, device=dev, dtype=torch.int32)
    ecum = torch.empty(Fdim + 1, device=dev, dtype=torch.int32)
    block_f = triton.next_power_of_2(Fdim + 1)
    _plan_kernel[(1,)](sorted_keys, start, ecum, P, Fdim, CHUNK, BLOCK_F=block_f, ITERS=P.bit_length() + 1, num_warps=4 if block_f <= 4096 else 8)
    auxt = dbaux = rank = start if rank is None or not has_aux else rank
    n_aux = 0
    if has_aux:
        n_aux = (n_dead + 7) // 8 * 8  # padded: the aux GEMM's operands stay aligned
        KA = aidx.shape[1]
        gd = torch.zeros(N, n_aux, device=dev, dtype=torch.float32)
        _aux_fill_kernel[(N,)](aidx, avals, gaux.contiguous(), rank, gd, KA, n_aux, n_aux, BLOCK_K=max(triton.next_power_of_2(KA), 16))
        auxt = torch.mm(gd.t(), h if h.dtype == torch.float32 else h.float())  # (n_aux, d): the dead features' dW rows
        dbaux = gd.sum(0)
    dw = torch.empty(d, Fdim, device=dev, dtype=torch.float32)
    db = torch.empty(Fdim, device=dev, dtype=torch.float32)
    E = P // CHUNK + 1  # an upper bound on the extra chunks: sum over features of (ceil(run / CHUNK) - 1) < P / CHUNK
    ws = torch.empty(E, d, device=dev, dtype=torch.float32)
    wsb = torch.empty(E, device=dev, dtype=torch.float32)
    gvals, vals = gvals.contiguous(), vals.contiguous()
    d_tiles = triton.cdiv(d, _BLOCK_D)
    _dw_kernel[(E + Fdim, d_tiles)](
        h, order, gvals, vals, start, ecum, rank, auxt, dbaux, dw, db, ws, wsb, d, Fdim, K, E, n_aux, h.stride(0), CHUNK,
        BLOCK_P=_BLOCK_P, BLOCK_D=_BLOCK_D, SEARCH=max(Fdim.bit_length(), 1) + 1, HAS_AUX=has_aux, num_warps=_DW_WARPS,
    )
    _combine_kernel[(Fdim, d_tiles)](ecum, ws, wsb, dw, db, d, Fdim, BLOCK_D=_BLOCK_D)
    return dw, db


def _dense_weight_grads(h, idx, vals, gvals, aidx, avals, gaux, Fdim):
    """`_weight_grads` through a dense (N, F) gradient (scatter, one GEMM, a column sum). Cheaper than the sparse kernels when F is only a few times k:
    the GEMM does N * F * d work but runs at the tensor cores' speed, the gather is bound by memory and does N * k * d."""
    G = torch.zeros(h.shape[0], Fdim, device=h.device, dtype=torch.float32)
    if gvals is not None:
        G.scatter_(1, idx, torch.where(vals > 0, gvals, 0).float())  # the indices of a row are distinct: no collisions, so no atomics
    if gaux is not None and aidx.shape[1] > 0:
        G.scatter_(1, aidx, G.gather(1, aidx) + torch.where(avals > 0, gaux, 0).float())  # a feature may be in both sets: add
    return (h if h.dtype == torch.float32 else h.float()).t() @ G, G.sum(0)


def _input_grad(W, idx, gvals, vals, aidx, gaux, avals):
    """dh (N, d) = g_pre @ W.T as an embedding_bag over the rows of W.T: the active features' columns of W, weighted by their gradients."""
    wt = W.t().contiguous().float()
    ids, wts = [idx], [torch.where(vals > 0, gvals, 0) if gvals is not None else torch.zeros_like(vals)]
    if gaux is not None and aidx.shape[1] > 0:
        ids.append(aidx)
        wts.append(torch.where(avals > 0, gaux, 0))
    return F.embedding_bag(torch.cat(ids, 1), wt, per_sample_weights=torch.cat(wts, 1).float(), mode="sum")


class _TopKEncode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, W, b, k, dead, k_aux, n_dead):
        mm = torch.matmul(h, W)  # the GEMM: autocast and the TF32 setting apply exactly as they do to `h @ W`
        vals, idx, avals, aidx, rank = _select(mm, b, k, dead, k_aux, n_dead)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(h, W, vals, idx, avals, aidx, dead, rank)
            ctx.dims = (W.shape[1], n_dead, b.dtype)
        ctx.mark_non_differentiable(idx, aidx)
        ctx.set_materialize_grads(False)
        return vals, idx, avals, aidx

    @staticmethod
    @once_differentiable  # first-order only: the kernels have no derivative of their own
    def backward(ctx, gvals, _gidx, gaux, _gaidx):
        h, W, vals, idx, avals, aidx, dead, rank = ctx.saved_tensors
        Fdim, n_dead, b_dtype = ctx.dims
        dh = dw = db = None
        with torch.autocast(h.device.type, enabled=False):
            if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
                if Fdim <= DENSE_BACKWARD_RATIO * idx.shape[1]:
                    dw, db = _dense_weight_grads(h, idx, vals, gvals, aidx, avals, gaux, Fdim)
                else:
                    if rank is None and gaux is not None and aidx.shape[1] > 0:  # no kernel made the rank (the torch select path)
                        rank = torch.where(dead, dead.cumsum(0, dtype=torch.int32) - 1, -1).int()
                    dw, db = _weight_grads(h, idx, vals, gvals, aidx, avals, gaux, rank, n_dead or 0, Fdim)
                dw = dw.to(W.dtype) if ctx.needs_input_grad[1] else None
                db = db.to(b_dtype) if ctx.needs_input_grad[2] else None
            if ctx.needs_input_grad[0]:
                dh = _input_grad(W, idx, gvals, vals, aidx, gaux, avals).to(h.dtype)
        return dh, dw, db, None, None, None, None


def _use_triton(h, W, b) -> bool:
    return HAS_TRITON and h.is_cuda and W.is_cuda and b.is_cuda and h.dtype in _TL_DTYPE and W.dtype in _TL_DTYPE and h.shape[0] > 0


@torch.compiler.disable  # Python-side kernel launches, a sort and (without n_dead) a host sync: under torch.compile this is a graph break, not a trace
def topk_encode(h, W, b, k, dead=None, k_aux=0, n_dead=None):
    """TopK encoder with a sparse backward. h (N, d), W (d, F), b (F,), k <= F; `dead` (F,) bool and `k_aux` select the AuxK set.

    Returns (vals (N, k), idx (N, k) int64, aux_vals (N, min(k_aux, F)), aux_idx (N, min(k_aux, F)) int64) with the semantics of `topk_encode_reference`
    (see the module docstring for the dtype rule and the tie rule). `pre` is not returned, which is what lets the backward be sparse: gradients flow
    into `vals` and `aux_vals` (the indices are not differentiable) and from them to W, b and (if it requires grad) h.

    `n_dead` is `dead.sum()` as a Python int; pass it when the caller already has it (otherwise `topk_encode` reads it from the device: a sync).
    It must be exact. `dead` must not change between the forward and the backward (the function saves it, not a copy)."""
    if h.dim() != 2 or W.dim() != 2 or b.dim() != 1 or h.shape[1] != W.shape[0] or W.shape[1] != b.shape[0]:
        raise ValueError(f"expected h (N, d), W (d, F), b (F,), got {tuple(h.shape)}, {tuple(W.shape)}, {tuple(b.shape)}")
    if not 1 <= k <= W.shape[1]:
        raise ValueError(f"k must be in [1, F={W.shape[1]}], got {k}")
    if dead is not None:
        dead = dead.to(torch.bool).contiguous()
        if dead.shape != b.shape:
            raise ValueError(f"dead must have shape (F,) = {tuple(b.shape)}, got {tuple(dead.shape)}")
    if not _use_triton(h, W, b):
        return topk_encode_reference(h, W, b, k, dead, k_aux)
    if dead is None or k_aux <= 0:
        dead, k_aux, n_dead = None, 0, 0
    elif n_dead is None:
        n_dead = int(dead.sum())  # a device sync; pass n_dead when it is already known on the host
    return _TopKEncode.apply(h.contiguous() if h.stride(1) != 1 else h, W, b, k, dead, k_aux, n_dead)
