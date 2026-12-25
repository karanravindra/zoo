"""The tokenizer's refine head (`--refine-width`): a few 3x3 convolutions with SiLU and a residual, `img + conv(silu(conv(silu(conv(img)))))`, on the full-resolution image, as Triton kernels.

cuDNN is slow on it: the channels are 3 and 16, far too narrow for its tensor-core kernels, so the head costs 25 to 36 ms of a 200 ms training step (batch 128, 256 px) for 2% of the FLOPs. Here each
convolution is an implicit GEMM over a tile of pixels (nine taps, each a `tl.dot` of the shifted tile with that tap's (in, out) matrix, fp32 accumulate), in NHWC bf16 or fp16:

    forward   a1 = silu(conv(img)), a2 = silu(conv(a1)), out = img + conv(a2)      the bias, the activation and the residual in the epilogue; the activation's derivative d = silu'(z) is stored with a
    backward  g_{l-1} = dgrad(g_l) * d_{l-1}                                           the same kernel on the flipped, transposed weights, d in its epilogue; the residual's gradient is added to the image's
              dW_l = sum over pixels of the shifted input times g_l                      one kernel gathering the nine taps into one tile (an im2col in registers); fp32 partials per program, summed by torch (no atomics: deterministic)

The activations a and their derivatives d are kept (bf16), so no kernel evaluates a sigmoid inside its tap loop (it was 9 times per element). The weights stay fp32 parameters of the `nn.Sequential` (so checkpoints are the same as with cuDNN); the packing into (tap, in, out)
matrices padded to 16 channels is plain autograd-tracked torch, and the gradients come back in fp32. `layers.heads.refined` picks it (`--refine-impl`) for bf16 or fp16 CUDA tensors with a width of 16, 32 or 64; anything else takes the `nn.Sequential`.

The ops are opaque to `torch.compile` and captured by CUDA graphs, like the expert kernels of `zoo.kernels.gmm`."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

BLOCK_P = 256  # pixels per program of the convolution kernels (swept on an RTX 5070 Ti at batch 128, 256 px)
WGRAD_BLOCK_P = 64  # pixels per tile of the weight-gradient kernel
WGRAD_KC = 256  # the columns of its gathered tile: KC // channels taps
CONV_WARPS, CONV_STAGES = 4, 2
WGRAD_WARPS, WGRAD_STAGES, WGRAD_PER_SM = 4, 2, 4  # programs per SM: the loop has few loads in flight, several programs hide their latency
WIDTHS = (16, 32, 64)  # the hidden widths the kernels take (a `tl.dot` needs 16 or more, and the tile is a power of two)


@triton.jit
def _conv_kernel(x, w, b, aux, y, d, H, W, P, CI: tl.constexpr, CO: tl.constexpr, AUXC: tl.constexpr, CIT: tl.constexpr, COT: tl.constexpr, HAS_BIAS: tl.constexpr, EPI: tl.constexpr, BLOCK: tl.constexpr):
    """y[p] = sum over the nine taps of x[p + offset(tap)] @ w[tap], with x (P, CI), w (9, CIT, COT) float32 and y (P, CO); zero padding at the image's border.
    EPI: 0 nothing, 1 add aux (P, AUXC) (the residual), 2 multiply by aux (P, CO) (the derivative of the activation, for the gradient), 3 the activation: y = silu(y), d = silu'(y)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = offs < P
    col = offs % W
    row = (offs // W) % H
    ci = tl.arange(0, CIT)
    co = tl.arange(0, COT)
    acc = tl.zeros((BLOCK, COT), dtype=tl.float32)
    for tap in tl.static_range(9):
        dy = tap // 3 - 1
        dx = tap % 3 - 1
        ok = inside & (row + dy >= 0) & (row + dy < H) & (col + dx >= 0) & (col + dx < W)
        a = tl.load(x + (offs + dy * W + dx)[:, None] * CI + ci[None, :], mask=ok[:, None] & (ci[None, :] < CI), other=0.0)
        wt = tl.load(w + tap * CIT * COT + ci[:, None] * COT + co[None, :]).to(a.dtype)
        acc = tl.dot(a, wt, acc)
    if HAS_BIAS:
        acc += tl.load(b + co)[None, :]
    out = inside[:, None] & (co[None, :] < CO)
    if EPI == 1:
        acc += tl.load(aux + offs[:, None] * AUXC + co[None, :], mask=out & (co[None, :] < AUXC), other=0.0).to(tl.float32)
    if EPI == 2:
        acc = acc * tl.load(aux + offs[:, None] * AUXC + co[None, :], mask=out, other=0.0).to(tl.float32)
    if EPI == 3:
        s = tl.sigmoid(acc)
        tl.store(d + offs[:, None] * CO + co[None, :], (s * (1.0 + acc * (1.0 - s))).to(d.dtype.element_ty), mask=out)
        acc = acc * s
    tl.store(y + offs[:, None] * CO + co[None, :], acc.to(y.dtype.element_ty), mask=out)


@triton.jit
def _wgrad_kernel(a, g, dw, db, H, W, P, tiles, CI: tl.constexpr, CO: tl.constexpr, CIT: tl.constexpr, COT: tl.constexpr, BLOCK: tl.constexpr, KC: tl.constexpr):
    """dw[pid, tap] = sum over this program's pixels p of g[p]^T @ a[p + offset(tap)] (COT, CIT: the transpose of the weight's (in, out)), for the taps of this program's chunk, and db[pid] = sum of g[p]: partials, one
    per program, for torch to add up. A chunk is `KC // CI` taps: their shifted inputs (the CI real channels, not the padded tile) are gathered into one (pixels, KC) tile, an im2col in registers, so each tile of pixels is one `tl.dot`, not one per tap."""
    pid = tl.program_id(0)
    chunk = tl.program_id(1)
    TPC: tl.constexpr = KC // CI
    kk = tl.arange(0, KC)
    tap = chunk * TPC + kk // CI
    cc = kk % CI
    dy = tap // 3 - 1
    dx = tap % 3 - 1
    kvalid = tap < 9
    co = tl.arange(0, COT)
    acc = tl.zeros((COT, KC), dtype=tl.float32)
    accb = tl.zeros((COT,), dtype=tl.float32)
    for t in range(tiles):
        offs = (pid * tiles + t) * BLOCK + tl.arange(0, BLOCK)
        inside = offs < P
        col = offs % W
        row = (offs // W) % H
        gt = tl.load(g + offs[:, None] * CO + co[None, :], mask=inside[:, None] & (co[None, :] < CO), other=0.0)
        accb += tl.sum(gt.to(tl.float32), 0)
        r = row[:, None] + dy[None, :]
        c = col[:, None] + dx[None, :]
        ok = inside[:, None] & kvalid[None, :] & (r >= 0) & (r < H) & (c >= 0) & (c < W)
        x = tl.load(a + (offs[:, None] + dy[None, :] * W + dx[None, :]) * CI + cc[None, :], mask=ok, other=0.0, cache_modifier=".ca")  # through L1: the nine taps read the same lines
        acc = tl.dot(tl.trans(gt), x, acc)
    tl.store(dw + ((pid * 9 + tap[None, :]) * CIT + cc[None, :]) * COT + co[:, None], acc, mask=kvalid[None, :])  # stored as (in, out); the padded input channels stay zero
    if chunk == 0:
        tl.store(db + pid * COT + co, accb)


_SMS: dict = {}


def _programs(device: torch.device) -> int:
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return WGRAD_PER_SM * _SMS[device]


def _launch_conv(x, w, b, aux, out_channels: int, epilogue: int, d: Optional[torch.Tensor]) -> torch.Tensor:
    x, w = x.contiguous(), w.contiguous()  # the kernels index them as dense NHWC and (9, in, out)
    bs, h, wd, c = x.shape
    p = bs * h * wd
    assert p * max(c, out_channels) < 2**31, "the pixel offsets are int32"
    y = x.new_empty(bs, h, wd, out_channels)
    a = aux.contiguous() if aux is not None else x
    b = b.contiguous() if b is not None else None
    _conv_kernel[(triton.cdiv(p, BLOCK_P),)](x, w, b if b is not None else w, a, y, d if d is not None else y, h, wd, p, CI=c, CO=out_channels, AUXC=a.shape[-1], CIT=w.shape[1], COT=w.shape[2],
                                             HAS_BIAS=b is not None, EPI=epilogue, BLOCK=BLOCK_P, num_warps=CONV_WARPS, num_stages=CONV_STAGES)  # fmt: skip
    return y


@torch.library.custom_op("titok::conv", mutates_args=())
def conv(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], aux: Optional[torch.Tensor], out_channels: int, epilogue: int) -> torch.Tensor:
    """One 3x3 convolution of x (B, H, W, C) NHWC with w (9, CIT, COT) float32 (tap = 3 * row + column, zero padded to the tile sizes) and the optional bias b (COT,): (B, H, W, out_channels).
    The epilogue: 0 nothing, 1 plus aux (the residual), 2 times aux (the derivative of the activation)."""
    return _launch_conv(x, w, b, aux, out_channels, epilogue, None)


@conv.register_fake
def _(x, w, b, aux, out_channels, epilogue):
    return x.new_empty(x.shape[0], x.shape[1], x.shape[2], out_channels)


@torch.library.custom_op("titok::conv_silu", mutates_args=())
def conv_silu(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`conv` followed by silu: the activation a (B, H, W, out_channels) and its derivative d = silu'(conv), both in x's dtype."""
    d = x.new_empty(x.shape[0], x.shape[1], x.shape[2], out_channels)
    return _launch_conv(x, w, b, None, out_channels, 3, d), d


@conv_silu.register_fake
def _(x, w, b, out_channels):
    return x.new_empty(x.shape[0], x.shape[1], x.shape[2], out_channels), x.new_empty(x.shape[0], x.shape[1], x.shape[2], out_channels)


@torch.library.custom_op("titok::conv_wgrad", mutates_args=())
def conv_wgrad(a: torch.Tensor, g: torch.Tensor, tile_in: int, tile_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of a convolution's packed weight (9, tile_in, tile_out) and bias (tile_out,), both float32, from its input a (B, H, W, C) and the gradient g (B, H, W, C') of its output."""
    a, g = a.contiguous(), g.contiguous()
    bs, h, wd, c = a.shape
    p = bs * h * wd
    n_tiles = triton.cdiv(p, WGRAD_BLOCK_P)
    programs = min(n_tiles, _programs(a.device))
    tiles = triton.cdiv(n_tiles, programs)
    programs = triton.cdiv(n_tiles, tiles)
    dw = torch.zeros(programs, 9, tile_in, tile_out, dtype=torch.float32, device=a.device)
    db = torch.empty(programs, tile_out, dtype=torch.float32, device=a.device)
    kc = min(WGRAD_KC, triton.next_power_of_2(9 * c))  # all nine taps in one tile when they fit
    chunks = triton.cdiv(9, kc // c)
    _wgrad_kernel[(programs, chunks)](a, g, dw, db, h, wd, p, tiles, CI=c, CO=g.shape[-1], CIT=tile_in, COT=tile_out, BLOCK=WGRAD_BLOCK_P, KC=kc, num_warps=WGRAD_WARPS, num_stages=WGRAD_STAGES)
    return dw.sum(0), db.sum(0)


@conv_wgrad.register_fake
def _(a, g, tile_in, tile_out):
    return a.new_empty(9, tile_in, tile_out, dtype=torch.float32), a.new_empty(tile_out, dtype=torch.float32)


class _Refine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *params):
        n = len(params) // 2
        h, acts, ds = x, [], []
        for layer in range(n):
            w, b = params[2 * layer], params[2 * layer + 1]
            if layer == n - 1:
                h = conv(h, w, b, x, x.shape[-1], 1)  # the last convolution adds the image: the residual
            else:
                h, d = conv_silu(h, w, b, w.shape[2])
                acts.append(h)
                ds.append(d)
        ctx.n = n
        ctx.save_for_backward(x, *params, *acts, *ds)
        return h

    @staticmethod
    def backward(ctx, dout):
        n = ctx.n
        x, *saved = ctx.saved_tensors
        params, acts, ds = saved[: 2 * n], saved[2 * n : 3 * n - 1], saved[3 * n - 1 :]
        dout = dout.contiguous()
        g, dx = dout, None
        grads: list = [None] * (2 * n)
        for layer in reversed(range(n)):
            w = params[2 * layer]
            a = x if layer == 0 else acts[layer - 1]
            if ctx.needs_input_grad[1 + 2 * layer] or ctx.needs_input_grad[2 + 2 * layer]:
                grads[2 * layer], grads[2 * layer + 1] = conv_wgrad(a, g, w.shape[1], w.shape[2])
            if layer > 0:
                g = conv(g, w.flip(0).transpose(1, 2).contiguous(), None, ds[layer - 1], a.shape[-1], 2)  # the gradient of the previous pre-activation
            elif ctx.needs_input_grad[0]:
                dx = conv(g, w.flip(0).transpose(1, 2).contiguous(), None, dout, x.shape[-1], 1)  # plus the residual's gradient
        return (dx, *grads)


def _pack(conv2d: nn.Conv2d, last: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The convolution's weight as (9, in, out) and its bias, zero padded to the kernels' tiles (16 channels or more)."""
    co, ci = conv2d.weight.shape[:2]
    cit, cot = max(16, triton.next_power_of_2(ci)), max(16, triton.next_power_of_2(co))
    w = conv2d.weight.permute(2, 3, 1, 0).reshape(9, ci, co)
    return F.pad(w, (0, cot - co, 0, cit - ci)).float().contiguous(), F.pad(conv2d.bias, (0, cot - co)).float().contiguous()  # a view when there is nothing to pad: dense for the kernels


def usable(img: torch.Tensor, head: nn.Sequential) -> bool:
    """Whether the kernels take this input: a bf16 or fp16 CUDA image, three channels, and hidden convolutions of a supported width."""
    convs = [m for m in head if isinstance(m, nn.Conv2d)]
    return img.is_cuda and img.dtype in (torch.bfloat16, torch.float16) and img.shape[1] == 3 and all(c.out_channels in WIDTHS for c in convs[:-1])


def refine_triton(img: torch.Tensor, head: nn.Sequential) -> torch.Tensor:
    """`img + head(img)` with the kernels. img (B, 3, H, W) bf16 or fp16; differentiable in it and in the head's parameters. The result is a channels-last view of an NHWC tensor."""
    convs = [m for m in head if isinstance(m, nn.Conv2d)]
    params = [t for i, c in enumerate(convs) for t in _pack(c, i == len(convs) - 1)]
    out = _Refine.apply(img.permute(0, 2, 3, 1).contiguous(), *params)
    return out.permute(0, 3, 1, 2)
