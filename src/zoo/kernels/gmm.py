"""Triton kernels for the routed experts of a mixture of experts: a grouped GEMM, and the whole routed MLP (gather, SwiGLU experts, weighted combine) as fused kernels with their backward pass.

`torch.nn.functional.grouped_mm` is one cutlass kernel on Hopper and datacenter Blackwell, but on other GPUs (an RTX 5070 Ti, sm_120) it is a loop of one GEMM per expert plus a copy of the group offsets to the host:
32 launches and a host sync per call, about 45 calls a step, and a CUDA graph cannot capture the copy. Here the rows are sorted by expert with no padding and the offsets stay on the device: a program finds its
expert by scanning them, so the launch grid is static (an upper bound on the tiles, programs past the real ones exit), nothing syncs, and the ops are captured by CUDA graphs and opaque to `torch.compile`.

`grouped_gemm` is the plain grouped GEMM, `y[rows of expert e] = x[rows of expert e] @ w[e].T`, differentiable in both. `routed_mlp` is what the model uses: the routing is a permutation of the (token, k) slots,
`order` (the slot of each row once sorted by expert) and `back` (its inverse), and the routed MLP of a layer is

    forward   g, u, h = x[order // k] @ w1[e].T, x[order // k] @ w3[e].T, silu(g) * u   one kernel, the rows gathered while loaded (no copy of x per slot), g, u and h kept for the backward pass
              out = h @ w2[e].T                                                            the grouped GEMM
              y[t] = sum over k of weight[t, k] * out[back[t * k + j]]                       one gather kernel
    backward  dh~ = dy[t] @ w2[e], the dy rows gathered while loaded; dh = weight * dh~; dg, du = silu-backward of dh, g and u   one grouped GEMM with that epilogue. Its accumulator also gives the routing weight's gradient, sum over n of h * dh~,
                                                                                                        so neither the down projection's output nor weight * dy is ever written or kept
              dxs = dg @ w1[e] + du @ w3[e], dx[t] = sum over k of dxs[back[...]]            one two-input GEMM and the gather kernel (not a scatter-add into the tokens)
              dw2 = (weight * dy[t]).T @ h, dw1 = dg.T @ x[order // k], dw3 = du.T @ x[order // k]   the weight-gradient kernel with dy gathered and scaled as it is loaded, and one that gathers x and does dw1 and dw3 together

The kernels launch their tiles in an order that keeps what they share in L2 (`TILES`): the activations are larger than L2, so the column tiles of a row tile run together. `routed_mlp` returns the compute dtype if asked, which halves the gradient the backward gathers.

Imported only by a model with experts, so the Triton import stays out of dense models and the scoring CLIs."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_expert(offs, tile, E: tl.constexpr, BLOCK_M: tl.constexpr):
    """The expert of row tile `tile`, the first row of the tile and the end row of the expert (-1 for the expert past the last tile). The tiles of the experts are laid end to end, expert e taking
    ceil(rows / BLOCK_M) of them, `offs[e]` being the end row of expert e."""
    expert = tl.full([], -1, tl.int32)
    row0 = tl.zeros([], tl.int32)
    row_end = tl.zeros([], tl.int32)
    start = tl.zeros([], tl.int32)
    tiles_before = tl.zeros([], tl.int32)
    for e in range(E):
        end = tl.load(offs + e)
        n_tiles = (end - start + BLOCK_M - 1) // BLOCK_M
        hit = (tile >= tiles_before) & (tile < tiles_before + n_tiles)
        expert = tl.where(hit, e, expert)
        row0 = tl.where(hit, start + (tile - tiles_before) * BLOCK_M, row0)
        row_end = tl.where(hit, end, row_end)
        tiles_before += n_tiles
        start = end
    return expert, row0, row_end


@triton.jit
def _gmm_kernel(x, w, y, offs, N, K, sxm, swe, swk, swn, sym, x2, w_2, E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DUAL: tl.constexpr, N_FIRST: tl.constexpr):
    """y[r, :] = x[r, :] @ W[e] for the rows r of expert e (`offs[e - 1]` to `offs[e]`), where W[e][k, n] is read at `w + e * swe + k * swk + n * swn`. One program per (row tile, column tile).
    DUAL: add x2[r, :] @ W2[e] (`w_2`, the same strides) before storing.
    N_FIRST: the column tiles of a row tile are neighbours in launch order (axis 0), so they run together and read its rows from L2 once."""
    if N_FIRST:
        pid_n = tl.program_id(0)
        tile = tl.program_id(1)
    else:
        tile = tl.program_id(0)
        pid_n = tl.program_id(1)
    expert, row0, row_end = _tile_expert(offs, tile, E, BLOCK_M)
    if expert >= 0:
        rows = row0 + tl.arange(0, BLOCK_M)
        rmask = rows < row_end
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cmask = cols < N
        arow = rows[:, None].to(tl.int64) * sxm
        wbase = expert.to(tl.int64) * swe
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            kmask = ks < K
            amask = rmask[:, None] & kmask[None, :]
            bmask = kmask[:, None] & cmask[None, :]
            boff = wbase + ks[:, None] * swk + cols[None, :] * swn
            acc = tl.dot(tl.load(x + arow + ks[None, :], mask=amask, other=0.0), tl.load(w + boff, mask=bmask, other=0.0), acc)
            if DUAL:
                acc = tl.dot(tl.load(x2 + arow + ks[None, :], mask=amask, other=0.0), tl.load(w_2 + boff, mask=bmask, other=0.0), acc)
        tl.store(y + rows[:, None].to(tl.int64) * sym + cols[None, :], acc.to(y.dtype.element_ty), mask=rmask[:, None] & cmask[None, :])


@triton.jit
def _down_bwd_kernel(dy, order, weight, w2, g, u, h, dg, du, dwp, offs, M, N, K, sdy, swe, swk, swn, TOPK: tl.constexpr, E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, N_FIRST: tl.constexpr):
    """The backward of the down projection and the SwiGLU for the rows r of expert e, slot s = order[r], token s // TOPK, whose output was combined as y[token] += weight[s] * out[r] with out = h @ W2[e].T.
    With dh~ = dy[token] @ W2[e] (N = hidden, K = dim reduced, W2[e][k, n] at `w2 + e * swe + k * swk + n * swn`; the dy rows are gathered as they are loaded) the gradient of h is dh = weight[s] * dh~, and what is stored is
    its gradient through h = silu(g) * u: dg and du. The gradient of the routing weight, dy[token] . out[r] = sum over n of h[r, n] * dh~[r, n], is summed over this program's N tile into dwp[pid_n, s] (the caller sums the tiles)."""
    if N_FIRST:
        pid_n = tl.program_id(0)
        tile = tl.program_id(1)
    else:
        tile = tl.program_id(0)
        pid_n = tl.program_id(1)
    expert, row0, row_end = _tile_expert(offs, tile, E, BLOCK_M)
    if expert >= 0:
        rows = row0 + tl.arange(0, BLOCK_M)
        rmask = rows < row_end
        slot = tl.load(order + rows, mask=rmask, other=0)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cmask = cols < N
        arow = (slot // TOPK)[:, None] * sdy
        wbase = expert.to(tl.int64) * swe
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            kmask = ks < K
            a = tl.load(dy + arow + ks[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(w2.dtype.element_ty)
            acc = tl.dot(a, tl.load(w2 + wbase + ks[:, None] * swk + cols[None, :] * swn, mask=kmask[:, None] & cmask[None, :], other=0.0), acc)
        off = rows[:, None].to(tl.int64) * N + cols[None, :]
        omask = rmask[:, None] & cmask[None, :]
        hf = tl.load(h + off, mask=omask, other=0.0).to(tl.float32)
        tl.store(dwp + pid_n.to(tl.int64) * M + slot, tl.sum(acc * hf, 1), mask=rmask)
        wt = tl.load(weight + slot, mask=rmask, other=0.0)
        gf = tl.load(g + off, mask=omask, other=0.0).to(tl.float32)
        uf = tl.load(u + off, mask=omask, other=0.0).to(tl.float32)
        dh = (acc * wt[:, None]).to(dg.dtype.element_ty).to(tl.float32)  # rounded as the matmul's output would be
        sg = tl.sigmoid(gf)
        tl.store(dg + off, (dh * uf * sg * (1.0 + gf * (1.0 - sg))).to(dg.dtype.element_ty), mask=omask)
        tl.store(du + off, (dh * gf * sg).to(du.dtype.element_ty), mask=omask)


@triton.jit
def _gate_up_kernel(x, order, w1, w3, g, u, h, offs, N, K, sxm, TOPK: tl.constexpr, E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, N_FIRST: tl.constexpr):
    """g, u = A @ w1[e].T, A @ w3[e].T for the rows A = x[order // TOPK] of each expert (the gather is the load), and h = silu(g) * u, all three stored. g and u are rounded to the output dtype first, as separate
    matmuls would leave them, so h is the same as the unfused result."""
    if N_FIRST:
        pid_n = tl.program_id(0)
        tile = tl.program_id(1)
    else:
        tile = tl.program_id(0)
        pid_n = tl.program_id(1)
    expert, row0, row_end = _tile_expert(offs, tile, E, BLOCK_M)
    if expert >= 0:
        rows = row0 + tl.arange(0, BLOCK_M)
        rmask = rows < row_end
        token = tl.load(order + rows, mask=rmask, other=0) // TOPK
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cmask = cols < N
        arow = token[:, None] * sxm
        wbase = expert.to(tl.int64) * N * K
        acc_g = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        acc_u = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            kmask = ks < K
            a = tl.load(x + arow + ks[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0)
            boff = wbase + cols[None, :] * K + ks[:, None]
            bmask = kmask[:, None] & cmask[None, :]
            acc_g = tl.dot(a, tl.load(w1 + boff, mask=bmask, other=0.0), acc_g)
            acc_u = tl.dot(a, tl.load(w3 + boff, mask=bmask, other=0.0), acc_u)
        gq = acc_g.to(g.dtype.element_ty)
        uq = acc_u.to(u.dtype.element_ty)
        gf = gq.to(tl.float32)
        off = rows[:, None].to(tl.int64) * N + cols[None, :]
        omask = rmask[:, None] & cmask[None, :]
        tl.store(g + off, gq, mask=omask)
        tl.store(u + off, uq, mask=omask)
        tl.store(h + off, (gf * tl.sigmoid(gf) * uq.to(tl.float32)).to(h.dtype.element_ty), mask=omask)


@triton.jit
def _gmm_dw_kernel(dy, x, dw, offs, N, K, sdym, sxm, order, weight, TOPK: tl.constexpr, GATHER: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, E_LAST: tl.constexpr, SPLIT: tl.constexpr):
    """dw[e] = dy[rows of e].T @ x[rows of e], (N, K). An expert with no rows gets zeros. One program per (expert, split, N tile, K tile), looping over its share of the expert's rows (SPLIT = 1: all of them; more: the shares are partial sums in float32, (E * SPLIT, N, K), that the caller adds up). E_LAST: the expert is the slowest grid axis,
    so the tiles of one expert run together and read its rows from L2 once. GATHER: the gradient rows are not `dy`'s own but weight[s] * dy[s // TOPK] for the slot s = order[r] of each row r (the combine's backward, never written out)."""
    if E_LAST:
        es = tl.program_id(2)
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
    else:
        es = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
    e = es // SPLIT
    first = tl.load(offs + e - 1, mask=e > 0, other=0)
    last = tl.load(offs + e)
    per = ((last - first + BLOCK_M - 1) // BLOCK_M + SPLIT - 1) // SPLIT * BLOCK_M  # this program's share of the expert's rows: whole row blocks, SPLIT shares per expert
    start = first + (es % SPLIT) * per
    end = tl.minimum(last, start + per)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    cmask = cols < N
    kmask = ks < K
    acc = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
    for r0 in range(start, end, BLOCK_M):
        rows = r0 + tl.arange(0, BLOCK_M)
        rmask = rows < end
        if GATHER:
            slot = tl.load(order + rows, mask=rmask, other=0)
            wt = tl.load(weight + slot, mask=rmask, other=0.0)
            g = (tl.load(dy + (slot // TOPK)[:, None] * sdym + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32) * wt[:, None]).to(x.dtype.element_ty)  # (rows, N tile)
        else:
            g = tl.load(dy + rows[:, None].to(tl.int64) * sdym + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)  # (rows, N tile)
        a = tl.load(x + rows[:, None].to(tl.int64) * sxm + ks[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0)  # (rows, K tile)
        acc = tl.dot(tl.trans(g), a, acc)
    tl.store(dw + es.to(tl.int64) * N * K + cols[:, None] * K + ks[None, :], acc.to(dw.dtype.element_ty), mask=cmask[:, None] & kmask[None, :])


@triton.jit
def _dw_gate_up_kernel(dg, du, x, order, dw1, dw3, offs, N, K, TOPK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, E_LAST: tl.constexpr, SPLIT: tl.constexpr):
    """dw1[e] = dg[rows of e].T @ A and dw3[e] = du[rows of e].T @ A for the rows A = x[order // TOPK] (gathered as they are loaded), (N, K) each. dg and du are (rows, N), x is (tokens, K). E_LAST as in `_gmm_dw_kernel`."""
    if E_LAST:
        es = tl.program_id(2)
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
    else:
        es = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
    e = es // SPLIT
    first = tl.load(offs + e - 1, mask=e > 0, other=0)
    last = tl.load(offs + e)
    per = ((last - first + BLOCK_M - 1) // BLOCK_M + SPLIT - 1) // SPLIT * BLOCK_M  # this program's share of the expert's rows: whole row blocks, SPLIT shares per expert
    start = first + (es % SPLIT) * per
    end = tl.minimum(last, start + per)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    cmask = cols < N
    kmask = ks < K
    acc1 = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
    acc3 = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
    for r0 in range(start, end, BLOCK_M):
        rows = r0 + tl.arange(0, BLOCK_M)
        rmask = rows < end
        token = tl.load(order + rows, mask=rmask, other=0) // TOPK
        a = tl.load(x + token[:, None] * K + ks[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0)
        roff = rows[:, None].to(tl.int64) * N + cols[None, :]
        rcmask = rmask[:, None] & cmask[None, :]
        acc1 = tl.dot(tl.trans(tl.load(dg + roff, mask=rcmask, other=0.0)), a, acc1)
        acc3 = tl.dot(tl.trans(tl.load(du + roff, mask=rcmask, other=0.0)), a, acc3)
    off = es.to(tl.int64) * N * K + cols[:, None] * K + ks[None, :]
    omask = cmask[:, None] & kmask[None, :]
    tl.store(dw1 + off, acc1.to(dw1.dtype.element_ty), mask=omask)
    tl.store(dw3 + off, acc3.to(dw3.dtype.element_ty), mask=omask)


@triton.jit
def _combine_kernel(src, back, weight, y, D, TOPK: tl.constexpr, HAS_WEIGHT: tl.constexpr, BLOCK_D: tl.constexpr):
    """y[t] = sum over j < TOPK of weight[t * TOPK + j] * src[back[t * TOPK + j]], accumulated in float32: the rows of a token's slots gathered from where they were sorted to. One program per (token, D tile)."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D
    acc = tl.zeros([BLOCK_D], tl.float32)
    for j in range(TOPK):
        row = tl.load(src + tl.load(back + t * TOPK + j) * D + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            row = row * tl.load(weight + t * TOPK + j)
        acc += row
    tl.store(y + t * D + cols, acc.to(y.dtype.element_ty), mask=mask)


# (rows, columns, reduction, warps, stages) of each kernel's tile, from a sweep on an RTX 5070 Ti with routing skewed like a trained model's (the busiest expert at about twice the mean load).
# The row-tile kernels add a sixth entry, the launch order: True puts the column tiles of a row tile next to each other (grid axis 0), so they run together and read its rows from L2 once (the rows are larger than L2: 75 MB at the L6 shape); False puts the row tiles of an expert together, which shares its weights instead
TILES = {"gmm": (64, 128, 32, 4, 3, True), "dual": (64, 64, 32, 4, 3, True), "silu": (64, 64, 64, 4, 3, True), "gate_up": (64, 64, 32, 4, 3, False), "dw": (32, 64, 128, 4, 3, True), "dw_down": (32, 64, 128, 4, 3, True), "dw_gate_up": (32, 32, 128, 4, 3, True)}
# With a few experts (the tokenizer's 2) each expert's weights are small, and what the tiles of a row block share is the activations: launching the column tiles of a row block together (`n_first`) is 1.56x faster
# for `gate_up`, and the weight-gradient kernels like other tiles; swept at 49152 tokens, 384 -> 512 -> 384 (the other kernels' tiles were already as good). An entry missing here is the one of `TILES`.
FEW_EXPERTS = 4
TILES_FEW = {"gate_up": (64, 64, 32, 4, 3, True), "dw_down": (32, 128, 128, 4, 5, True), "dw_gate_up": (32, 32, 64, 2, 3, True)}


def _tiles(kind: str, experts: int) -> tuple:
    return TILES_FEW[kind] if experts <= FEW_EXPERTS and kind in TILES_FEW else TILES[kind]


_SMS: dict = {}


def _splits(m: int, e: int, programs: int, block_m: int, device: torch.device) -> int:
    """How many shares to cut each expert's rows into for a weight-gradient kernel. It has one program per (expert, N tile, K tile) looping over all the expert's rows, which is plenty of programs with many experts but
    a fraction of a wave on the GPU with a few (2 experts, 512 x 384: 48 to 96 programs on 70 SMs): the rows are split until there are about 4 programs per SM, at most 16 ways and no share under 8 row blocks of the
    average expert. Static shapes only, so nothing syncs with the host. 1 = the unsplit kernel."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SMS.setdefault(index, torch.cuda.get_device_properties(index).multi_processor_count)
    return max(1, min(-(-4 * sms // programs), 16, m // (e * block_m * 8)))


def _row_tile(m: int, e: int, rows: int) -> int:
    """Rows per tile: `rows`, unless a tile bigger than an expert's average is mostly masked rows (decoding a token uses `top_k` rows)."""
    return rows if m >= 32 * e else 16


def _launch(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, offs: torch.Tensor, n: int, k: int, swk: int, swn: int, x2: torch.Tensor | None = None, w2: torch.Tensor | None = None) -> None:
    """The row-tile kernel for `y = x @ W` with W[e][k, n] at strides (swk, swn) in `w` (E, ., .); n outputs, k reduced. `x2`/`w2` add a second product."""
    e, m = len(offs), len(x)
    rows, cols, red, warps, stages, n_first = _tiles("dual" if x2 is not None else "gmm", e)
    block_m, block_n = _row_tile(m, e, rows), min(cols, max(triton.next_power_of_2(n), 16))
    m_tiles, n_tiles = triton.cdiv(m, block_m) + e, triton.cdiv(n, block_n)  # an upper bound on the row tiles: each expert wastes at most one
    grid = (n_tiles, m_tiles) if n_first else (m_tiles, n_tiles)
    _gmm_kernel[grid](x, w, y, offs, n, k, x.stride(0), w.stride(0), swk, swn, y.stride(0), x if x2 is None else x2, w if w2 is None else w2,
                      E=e, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=red, DUAL=x2 is not None, N_FIRST=n_first, num_warps=warps, num_stages=stages)


@torch.library.custom_op("zoomoe::gmm", mutates_args=())
def gmm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """x (M, K) rows sorted by expert, w (E, N, K), offs (E,) int32: the end row of each expert. Returns (M, N)."""
    x, w = x.contiguous(), w.contiguous()
    y = x.new_empty(len(x), w.shape[1])
    _launch(x, w, y, offs, w.shape[1], w.shape[2], 1, w.shape[2])
    return y


@gmm.register_fake
def _(x, w, offs):
    return x.new_empty(len(x), w.shape[1])


@torch.library.custom_op("zoomoe::gmm_dx", mutates_args=())
def gmm_dx(dy: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """The gradient of `gmm` with respect to x: dy (M, N) @ w[e], (M, K)."""
    dy, w = dy.contiguous(), w.contiguous()
    dx = dy.new_empty(len(dy), w.shape[2])
    _launch(dy, w, dx, offs, w.shape[2], w.shape[1], w.shape[2], 1)
    return dx


@gmm_dx.register_fake
def _(dy, w, offs):
    return dy.new_empty(len(dy), w.shape[2])


@torch.library.custom_op("zoomoe::gmm_dw", mutates_args=())
def gmm_dw(dy: torch.Tensor, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """The gradient of `gmm` with respect to w: dy[rows of e].T @ x[rows of e], (E, N, K)."""
    dy, x = dy.contiguous(), x.contiguous()
    e, n, k = len(offs), dy.shape[1], x.shape[1]
    rows, cols, red, warps, stages, e_last = _tiles("dw", e)
    block_m = rows if len(x) >= 16 * e else 16
    block_n, block_k = min(cols, max(triton.next_power_of_2(n), 16)), min(red, max(triton.next_power_of_2(k), 16))
    n_tiles, k_tiles = triton.cdiv(n, block_n), triton.cdiv(k, block_k)
    split = _splits(len(x), e, n_tiles * k_tiles * e, block_m, x.device)
    dw = x.new_empty(e, n, k) if split == 1 else torch.empty(e * split, n, k, dtype=torch.float32, device=x.device)
    es = e * split
    _gmm_dw_kernel[(n_tiles, k_tiles, es) if e_last else (es, n_tiles, k_tiles)](dy, x, dw, offs, n, k, dy.stride(0), x.stride(0), offs, offs, TOPK=1, GATHER=False, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, E_LAST=e_last, SPLIT=split, num_warps=warps, num_stages=stages)
    return dw if split == 1 else dw.view(e, split, n, k).sum(1).to(x.dtype)


@gmm_dw.register_fake
def _(dy, x, offs):
    return x.new_empty(len(offs), dy.shape[1], x.shape[1])


def _setup_context(ctx, inputs, output) -> None:
    x, w, offs = inputs
    ctx.save_for_backward(x, w, offs)


def _backward(ctx, dy):
    x, w, offs = ctx.saved_tensors
    dx = gmm_dx(dy, w, offs) if ctx.needs_input_grad[0] else None
    dw = gmm_dw(dy, x, offs) if ctx.needs_input_grad[1] else None
    return dx, dw, None


gmm.register_autograd(_backward, setup_context=_setup_context)


def grouped_gemm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """`y[rows of expert e] = x[rows of expert e] @ w[e].T`, differentiable in `x` and `w`. x: (M, K) bf16 or fp16, the rows sorted by expert; w: (E, N, K), the same dtype;
    offs: (E,) int32 on the same device, the end row of each expert's rows (`counts.cumsum(0)`, so `offs[-1] == M`). An expert with no rows is fine."""
    return gmm(x, w, offs)


# The pieces of the fused routed MLP, each an opaque op (no autograd of its own: `routed_mlp`'s backward calls them).


@torch.library.custom_op("zoomoe::gate_up", mutates_args=())
def gate_up(x: torch.Tensor, order: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, offs: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x (T, K) tokens, order (M,) int64 slot of each sorted row, w1 and w3 (E, N, K): g, u and h = silu(g) * u of the rows x[order // top_k], each (M, N)."""
    x, w1, w3 = x.contiguous(), w1.contiguous(), w3.contiguous()
    m, n, k = len(order), w1.shape[1], w1.shape[2]
    g, u, h = (x.new_empty(m, n) for _ in range(3))
    e = len(offs)
    rows, cols, red, warps, stages, n_first = _tiles("gate_up", e)
    block_m, block_n = _row_tile(m, e, rows), min(cols, max(triton.next_power_of_2(n), 16))
    m_tiles, n_tiles = triton.cdiv(m, block_m) + e, triton.cdiv(n, block_n)
    _gate_up_kernel[(n_tiles, m_tiles) if n_first else (m_tiles, n_tiles)](x, order, w1, w3, g, u, h, offs, n, k, x.stride(0), TOPK=top_k, E=e, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=red, N_FIRST=n_first, num_warps=warps, num_stages=stages)
    return g, u, h


@gate_up.register_fake
def _(x, order, w1, w3, offs, top_k):
    return tuple(x.new_empty(len(order), w1.shape[1]) for _ in range(3))


@torch.library.custom_op("zoomoe::combine", mutates_args=())
def combine(src: torch.Tensor, back: torch.Tensor, weight: Optional[torch.Tensor], top_k: int, dtype: torch.dtype) -> torch.Tensor:
    """src (M, D) rows in sorted order, back (M,) the sorted row of each slot (slot t * top_k + j is token t's j-th), weight (M,) float32 or None: (M / top_k, D) in `dtype`, the weighted sum of each token's rows."""
    src = src.contiguous()
    m, d = src.shape
    y = src.new_empty(m // top_k, d, dtype=dtype)
    block = min(1024, max(triton.next_power_of_2(d), 16))
    _combine_kernel[(m // top_k, triton.cdiv(d, block))](src, back, src if weight is None else weight, y, d, TOPK=top_k, HAS_WEIGHT=weight is not None, BLOCK_D=block, num_warps=4)
    return y


@combine.register_fake
def _(src, back, weight, top_k, dtype):
    return src.new_empty(src.shape[0] // top_k, src.shape[1], dtype=dtype)


@torch.library.custom_op("zoomoe::down_bwd", mutates_args=())
def down_bwd(dy: torch.Tensor, w2: torch.Tensor, g: torch.Tensor, u: torch.Tensor, h: torch.Tensor, order: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The backward of the combine, the down projection (w2 is (E, D, N)) and the SwiGLU, given dy (T, D) and the saved g, u and h (M, N): dg and du (M, N) and the routing weights' gradient (M,) float32, in slot order."""
    dy, w2 = dy.contiguous(), w2.contiguous()
    e, m, n, k = len(offs), len(g), g.shape[1], dy.shape[1]
    rows, cols, red, warps, stages, n_first = _tiles("silu", e)
    block_m, block_n = _row_tile(m, e, rows), min(cols, max(triton.next_power_of_2(n), 16))
    m_tiles, n_tiles = triton.cdiv(m, block_m) + e, triton.cdiv(n, block_n)
    dg, du, dwp = g.new_empty(g.shape), g.new_empty(g.shape), weight.new_empty(n_tiles, m)
    _down_bwd_kernel[(n_tiles, m_tiles) if n_first else (m_tiles, n_tiles)](dy, order, weight, w2, g, u, h, dg, du, dwp, offs, m, n, k, dy.stride(0), w2.stride(0), w2.stride(1), w2.stride(2),
                                                                         TOPK=top_k, E=e, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=red, N_FIRST=n_first, num_warps=warps, num_stages=stages)
    return dg, du, dwp.sum(0)


@down_bwd.register_fake
def _(dy, w2, g, u, h, order, weight, offs, top_k):
    return g.new_empty(g.shape), g.new_empty(g.shape), weight.new_empty(len(g))


@torch.library.custom_op("zoomoe::dw_down", mutates_args=())
def dw_down(dy: torch.Tensor, h: torch.Tensor, order: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, top_k: int) -> torch.Tensor:
    """The gradient of the down projection's weights, (E, D, N): dout[rows of e].T @ h[rows of e], where dout[r] = weight[s] * dy[s // top_k] for the slot s = order[r] (dy is (T, D))."""
    dy, h = dy.contiguous(), h.contiguous()
    e, n, k = len(offs), dy.shape[1], h.shape[1]
    rows, cols, red, warps, stages, e_last = _tiles("dw_down", e)
    block_m = rows if len(h) >= 16 * e else 16
    block_n, block_k = min(cols, max(triton.next_power_of_2(n), 16)), min(red, max(triton.next_power_of_2(k), 16))
    n_tiles, k_tiles = triton.cdiv(n, block_n), triton.cdiv(k, block_k)
    split = _splits(len(h), e, n_tiles * k_tiles * e, block_m, h.device)
    dw = h.new_empty(e, n, k) if split == 1 else torch.empty(e * split, n, k, dtype=torch.float32, device=h.device)
    es = e * split
    _gmm_dw_kernel[(n_tiles, k_tiles, es) if e_last else (es, n_tiles, k_tiles)](dy, h, dw, offs, n, k, dy.stride(0), h.stride(0), order, weight, TOPK=top_k, GATHER=True, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, E_LAST=e_last,
                                                                                SPLIT=split, num_warps=warps, num_stages=stages)
    return dw if split == 1 else dw.view(e, split, n, k).sum(1).to(h.dtype)


@dw_down.register_fake
def _(dy, h, order, weight, offs, top_k):
    return h.new_empty(len(offs), dy.shape[1], h.shape[1])


@torch.library.custom_op("zoomoe::dx_gate_up", mutates_args=())
def dx_gate_up(dg: torch.Tensor, du: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """dg @ w1[e] + du @ w3[e] (w1 and w3 are (E, N, K), dg and du (M, N)): (M, K), the gradient of the gathered rows."""
    dg, du, w1, w3 = dg.contiguous(), du.contiguous(), w1.contiguous(), w3.contiguous()
    dxs = dg.new_empty(len(dg), w1.shape[2])
    _launch(dg, w1, dxs, offs, w1.shape[2], w1.shape[1], w1.shape[2], 1, x2=du, w2=w3)
    return dxs


@dx_gate_up.register_fake
def _(dg, du, w1, w3, offs):
    return dg.new_empty(len(dg), w1.shape[2])


@torch.library.custom_op("zoomoe::dw_gate_up", mutates_args=())
def dw_gate_up(dg: torch.Tensor, du: torch.Tensor, x: torch.Tensor, order: torch.Tensor, offs: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """dw1 and dw3, each (E, N, K): dg[rows of e].T @ x[order // top_k] and du[rows of e].T @ x[order // top_k]."""
    dg, du, x = dg.contiguous(), du.contiguous(), x.contiguous()
    e, n, k = len(offs), dg.shape[1], x.shape[1]
    rows, cols, red, warps, stages, e_last = _tiles("dw_gate_up", e)
    block_m = rows if len(dg) >= 16 * e else 16
    block_n, block_k = min(cols, max(triton.next_power_of_2(n), 16)), min(red, max(triton.next_power_of_2(k), 16))
    n_tiles, k_tiles = triton.cdiv(n, block_n), triton.cdiv(k, block_k)
    split = _splits(len(dg), e, n_tiles * k_tiles * e, block_m, x.device)
    shape, dtype = ((e, n, k), x.dtype) if split == 1 else ((e * split, n, k), torch.float32)
    dw1, dw3 = torch.empty(shape, dtype=dtype, device=x.device), torch.empty(shape, dtype=dtype, device=x.device)
    es = e * split
    _dw_gate_up_kernel[(n_tiles, k_tiles, es) if e_last else (es, n_tiles, k_tiles)](dg, du, x, order, dw1, dw3, offs, n, k, TOPK=top_k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, E_LAST=e_last, SPLIT=split, num_warps=warps, num_stages=stages)
    if split > 1:
        dw1, dw3 = (w.view(e, split, n, k).sum(1).to(x.dtype) for w in (dw1, dw3))
    return dw1, dw3


@dw_gate_up.register_fake
def _(dg, du, x, order, offs, top_k):
    return x.new_empty(len(offs), dg.shape[1], x.shape[1]), x.new_empty(len(offs), dg.shape[1], x.shape[1])


class _RoutedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, back, weight, offs, w1, w3, w2, top_k, out_dtype):
        g, u, h = gate_up(x, order, w1, w3, offs, top_k)
        y = combine(gmm(h, w2, offs), back, weight, top_k, out_dtype)  # the down projection's output is not kept: the backward needs h, not it
        ctx.save_for_backward(x, order, back, weight, offs, w1, w3, w2, g, u, h)
        ctx.top_k = top_k
        return y

    @staticmethod
    def backward(ctx, dy):
        x, order, back, weight, offs, w1, w3, w2, g, u, h = ctx.saved_tensors
        dg, du, dweight = down_bwd(dy, w2, g, u, h, order, weight, offs, ctx.top_k)
        dw2 = dw_down(dy, h, order, weight, offs, ctx.top_k)
        dx = combine(dx_gate_up(dg, du, w1, w3, offs), back, None, ctx.top_k, x.dtype)
        dw1, dw3 = dw_gate_up(dg, du, x, order, offs, ctx.top_k)
        return dx, None, None, dweight, None, dw1, dw3, dw2, None, None


def routed_mlp(x: torch.Tensor, order: torch.Tensor, back: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor, top_k: int, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The routed experts of a layer on `x` (T, D) bf16 or fp16 tokens, as the module in the file docstring: (T, D) in `out_dtype`, `sum over j < top_k of weight[t, j] * expert_j(x[t])`, accumulated in float32.
    order (T * top_k,) int64: the (token, j) slot (t * top_k + j) of each row once the slots are sorted by expert; back: its inverse permutation; weight (T * top_k,) float32: the routing weight of each slot;
    offs (E,) int32: the end row of each expert; w1 and w3 (E, hidden, D), w2 (E, D, hidden): the experts' matrices in x's dtype. Differentiable in x, weight, w1, w3 and w2."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, w1, w3, w2)):
        return _RoutedMLP.apply(x, order, back, weight, offs, w1, w3, w2, top_k, out_dtype)
    _, _, h = gate_up(x, order, w1, w3, offs, top_k)  # not training: g and u are written and dropped, which costs a little (a variant that skips them would only matter for scoring)
    return combine(gmm(h, w2, offs), back, weight, top_k, out_dtype)
