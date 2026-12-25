"""Experimental opt-in fp32 CUDA RMSNorm for training, installed over `zoo.nn.norm.RMSNorm` modules.

The backward materializes one fp32 weight-gradient contribution per input
element before reducing it. This trades memory for a race-free reduction.
Higher-order derivatives through the fused path are not supported.
"""

from __future__ import annotations

from types import MethodType

import torch
import triton
import triton.language as tl

from zoo.nn.norm import RMSNorm


@triton.jit
def _forward(X, W, Y, R, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * D + col, col < D, 0)
    w = tl.load(W + col, col < D, 0)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    tl.store(Y + row.to(tl.int64) * D + col, (x * r) * w, col < D)
    tl.store(R + row, r)


@triton.jit
def _backward(X, W, G, R, DX, DW, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    at = row.to(tl.int64) * D + col
    x = tl.load(X + at, col < D, 0)
    w = tl.load(W + col, col < D, 0)
    g = tl.load(G + at, col < D, 0)
    r = tl.load(R + row)
    z = g * w
    dot = tl.sum(z * x, 0) / D
    dx = z * r - x * (r * r * r) * dot
    tl.store(DX + at, dx, col < D)
    tl.store(DW + at, g * (x * r), col < D)


@torch.library.custom_op("zoo_rmsnorm::forward", mutates_args=())
def _norm_forward(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    dim = x.shape[-1]
    rows = x.numel() // dim
    y = torch.empty_like(x)
    r = torch.empty((rows,), dtype=x.dtype, device=x.device)
    block = triton.next_power_of_2(dim)
    _forward[(rows,)](x, weight, y, r, dim, eps, block, num_warps=4 if block <= 2048 else 8, enable_fp_fusion=False)
    return y, r


@_norm_forward.register_fake
def _norm_forward_fake(x, weight, eps):
    return torch.empty_like(x), torch.empty((x.numel() // x.shape[-1],), dtype=x.dtype, device=x.device)


@torch.library.custom_op("zoo_rmsnorm::backward", mutates_args=())
def _norm_backward(x: torch.Tensor, weight: torch.Tensor, grad: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dim = x.shape[-1]
    rows = x.numel() // dim
    grad = grad.contiguous()
    dx = torch.empty_like(x)
    dw = torch.empty_like(x)
    block = triton.next_power_of_2(dim)
    _backward[(rows,)](x, weight, grad, r, dx, dw, dim, block, num_warps=4 if block <= 2048 else 8, enable_fp_fusion=False)
    return dx, dw


@_norm_backward.register_fake
def _norm_backward_fake(x, weight, grad, r):
    return torch.empty_like(x), torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    x, weight, _ = inputs
    _, r = output
    ctx.save_for_backward(x, weight, r)
    ctx.mark_non_differentiable(r)


def _autograd_backward(ctx, grad_y, grad_r):
    x, weight, r = ctx.saved_tensors
    dx, dw = _norm_backward(x, weight, grad_y, r)
    return dx, dw.reshape(-1, x.shape[-1]).sum(0), None


_norm_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


def _training_forward(self: RMSNorm, x: torch.Tensor) -> torch.Tensor:
    # Keep unsupported shapes and dtypes, including empty tensors, on the
    # original path. The upper limit bounds Triton's single-row block.
    if (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
            and self.weight.dtype == torch.float32 and self.weight.is_contiguous()
            and self.weight.device == x.device and x.ndim > 0
            and 0 < x.shape[-1] <= 65536 and x.shape[-1] == self.weight.numel()
            and x.numel() > 0):
        return _norm_forward(x, self.weight, self.eps)[0]
    return RMSNorm.forward(self, x)


def enable_training_norms(net: torch.nn.Module) -> None:
    """Install the experimental path on existing RMSNorms, before compile."""
    for module in net.modules():
        if isinstance(module, RMSNorm):
            module.forward = MethodType(_training_forward, module)
