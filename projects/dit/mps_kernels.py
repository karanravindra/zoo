"""Eager Metal kernels for the BF16 TiTok recipe. Weights stay in PyTorch's original layout and optimizer groups."""

from functools import cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mps_attention import APPLE_SILICON

from zoo.training.optim import BatchedMuon, newton_schulz_


def enabled(mode: str, x: torch.Tensor) -> bool:
    """Whether `--mps-kernels mode` applies to `x`: eager code on an Apple Silicon GPU."""
    return mode != "off" and APPLE_SILICON and x.is_mps and not torch.compiler.is_compiling()


@cache
def _lib(name="titok"):
    return torch.mps.compile_shader(Path(__file__).with_name(f"{name}.metal").read_text())


class MetalMuon(BatchedMuon):
    """Same parameter buckets, momentum and state format as BatchedMuon."""

    @staticmethod
    def _orthogonalize(x, ns_coefficients, ns_steps, eps):
        batch, rows, cols = x.shape
        if not (x.is_mps and x.dtype == torch.bfloat16 and min(rows, cols) == 128 and max(rows, cols) in (128, 256, 384)):
            return newton_schulz_(x, ns_coefficients, ns_steps, eps)
        lib = _lib("muon")
        a, b, c = ns_coefficients
        x.div_(torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_(min=eps))
        tall = rows > cols
        if tall:
            x = x.mT.contiguous()
        cols = x.size(-1)
        gram = x.new_empty(batch, 128, 128)
        poly, y = torch.empty_like(gram), torch.empty_like(x)
        for _ in range(ns_steps):
            lib.gram(x, gram, cols, threads=batch*10*32, group_size=32)
            lib.polynomial(gram, poly, b, c, threads=batch*10*32, group_size=32)
            lib.update(poly, x, y, cols, a, threads=batch*4*cols, group_size=32)
            x, y = y, x
        return x.mT.contiguous() if tall else x


def _mixed():
    return torch.is_autocast_enabled("mps") and torch.get_autocast_dtype("mps") == torch.bfloat16


def _rotate(x, cosine, sine, inverse):
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    layout = [x.size(1), x.size(2), *x.stride()[:3], int(inverse)]
    _lib().rotate_pairs(x, cosine, sine, y, layout, threads=x.numel() // 2)
    return y


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cosine, sine):
        ctx.save_for_backward(cosine, sine)
        return _rotate(x, cosine, sine, False)

    @staticmethod
    def backward(ctx, dy):
        return _rotate(dy, *ctx.saved_tensors, True), None, None


def rotate(x, cosine, sine):
    assert cosine.dtype == sine.dtype == torch.float32 and cosine.shape == sine.shape == (x.size(2), 32)
    return _RoPE.apply(x, cosine.contiguous(), sine.contiguous())


class _L1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target):
        signs = torch.empty_like(pred)
        partial = target.new_empty(pred.numel() // 96)
        _lib().rgb_l1(pred, target, signs, partial, pred.size(2)*pred.size(3), threads=pred.numel() // 3, group_size=32)
        ctx.save_for_backward(signs)
        return partial.sum() / pred.numel()

    @staticmethod
    def backward(ctx, grad):
        (signs,) = ctx.saved_tensors
        return signs * (grad / signs.numel()).to(signs.dtype), None


def l1(pred, target):
    if (pred.dtype == torch.bfloat16 and target.dtype == torch.float32 and not target.requires_grad
            and pred.shape == target.shape and pred.size(1) == 3 and pred.numel() % 96 == 0
            and pred.is_contiguous(memory_format=torch.channels_last) and target.is_contiguous()):
        return _L1.apply(pred, target)
    return F.l1_loss(pred.float(), target)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, branch):
        x = x.contiguous()
        weight = weight.contiguous()
        ctx.add = branch is not None
        ctx.set_materialize_grads(False)
        residual = torch.empty_like(x) if ctx.add else x
        y = torch.empty_like(x)
        _lib().rms(x, branch.contiguous() if ctx.add else x, weight, residual, y, int(ctx.add),
                   threads=x.numel() // 4, group_size=32)
        ctx.save_for_backward(residual, weight)
        return residual, y

    @staticmethod
    def backward(ctx, dr, dy):
        z, weight = ctx.saved_tensors
        if dy is None:
            return dr, None, dr.to(torch.bfloat16) if ctx.add else None
        if ctx.add and dr is None:
            dr = torch.zeros_like(z)
        dx, dw = torch.empty_like(z), torch.empty_like(z)
        db = torch.empty_like(z, dtype=torch.bfloat16) if ctx.add else None
        _lib().rms_grad(z, weight, dy.contiguous(), dr.contiguous() if ctx.add else z, dx, db if ctx.add else dx, dw,
                        int(ctx.add), threads=z.numel() // 4, group_size=32)
        return dx, dw.view(-1, 128).sum(0), db


def norm(x, layer, branch=None):
    if (isinstance(layer, nn.RMSNorm) and layer.eps == 1e-6 and x.size(-1) == 128 and x.numel()
            and x.dtype == layer.weight.dtype == torch.float32
            and (branch is None or (branch.dtype == torch.bfloat16 and branch.shape == x.shape))):
        return _RMS.apply(x, layer.weight, branch)
    z = x if branch is None else x + branch
    return z, layer(z)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        width = x.size(-1) // 2
        y = x.new_empty(*x.shape[:-1], width)
        _lib().gate(x, y, width, threads=y.numel())
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        _lib().gate_grad(x, dy.contiguous(), dx, dy.size(-1), threads=dy.numel())
        return dx


def swiglu(x, mlp):
    if not _mixed():
        return mlp(x)
    # Concatenating here keeps the two independent Muon updates and checkpoint keys.
    pair = F.linear(x, torch.cat((mlp.w1.weight, mlp.w3.weight)))
    return mlp.w2(_Gate.apply(pair.contiguous()))


def _nhwc(x):
    return x.contiguous(memory_format=torch.channels_last)


def _activation_grad(z, dy, up):
    dz = torch.empty_like(z)
    _lib().activation_grad(z, _nhwc(dy), dz, z.size(3) if up else 0, dy.size(1), threads=dz.numel())
    return dz


class _ShuffleSiLU(torch.autograd.Function):
    """Fuse just the pixel epilogue, keeping the standard channels-last convolution."""

    @staticmethod
    def forward(ctx, x):
        x = _nhwc(x)
        ctx.save_for_backward(x)
        b, c, h, w = x.shape
        y = x.new_empty(b, h*2, w*2, c//4)
        _lib().shuffle_silu(x, y, w, c//4, threads=x.numel())
        return y.permute(0, 3, 1, 2)

    @staticmethod
    def backward(ctx, dy):
        return _activation_grad(ctx.saved_tensors[0], dy, True)


class _Conv(torch.autograd.Function):
    """NHWC 3x3, padding 1. Fuse the output operation; use MPS's convolution gradients."""

    @staticmethod
    def forward(ctx, x, weight, bias, skip):
        b, ci, h, w = x.shape
        co = weight.size(0)
        scale = 2 if co == 64 else 1
        x = _nhwc(x)
        weight = weight.to(dtype=x.dtype, memory_format=torch.channels_last)
        y = x.new_empty(b, h*scale, w*scale, co//(scale*scale))
        z = x.new_empty(b, h, w, co).permute(0, 3, 1, 2) if co != 3 else x.new_empty(0)
        lib = _lib()
        if co == 3:
            fn = lib.rgb_skip if skip is not None else lib.rgb_out
        elif co == 64:
            fn = lib.upsample
        else:
            fn = lib.rgb_in if ci == 3 else lib.hidden
        fn(x, weight, bias.to(x.dtype), _nhwc(skip) if skip is not None else x, y, z, h, w,
           threads=b*h*w*scale*scale, group_size=32)
        ctx.skip = skip is not None
        ctx.save_for_backward(x, weight, z)
        return y.permute(0, 3, 1, 2)

    @staticmethod
    def backward(ctx, dy):
        x, weight, z = ctx.saved_tensors
        co = weight.size(0)
        dz = _activation_grad(z, dy, co == 64) if co != 3 else _nhwc(dy)
        dx, dw, db = torch.ops.aten.convolution_backward(
            dz, x, weight, [co], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, ctx.needs_input_grad[:3])
        return dx, dw, db, dy if ctx.skip else None


def _conv(x, layer, skip=None):
    assert x.dtype == torch.bfloat16 and x.size(3) % (8 if layer.out_channels == 64 else 32) == 0
    assert (x.size(1), layer.out_channels) in {(3, 16), (16, 16), (16, 64), (16, 3)}
    return _Conv.apply(x, layer.weight, layer.bias, skip)


def spatial(x, layers, mode):
    """Walk the spatial_head stages without replacing or renumbering modules."""
    if not _mixed():
        return layers(x)
    x = layers[1](layers[0](x))
    i = 2
    while i + 2 < len(layers):
        if mode == "fused" and x.size(1) == 16 and x.size(3) % 8 == 0:
            x = _conv(x, layers[i])
        else:
            x = _ShuffleSiLU.apply(layers[i](x))
        i += 3
    if i < len(layers) - 1:
        x = layers[i](x)  # odd factor of the patch size
    if mode == "fused" and x.size(1) == 16 and x.size(3) % 32 == 0:
        return _conv(x, layers[-1])
    return layers[-1](x)


def refine(img, layers, mode):
    img = _nhwc(img)
    if mode != "fused" or img.dtype != torch.bfloat16 or not _mixed() or layers[0].out_channels != 16 or img.size(3) % 32:
        return img + layers(img)
    x = img
    for i in range(0, len(layers)-1, 2):
        x = _conv(x, layers[i])
    return _conv(x, layers[-1], img)
