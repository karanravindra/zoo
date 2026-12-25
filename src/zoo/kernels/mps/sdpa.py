"""Metal scaled dot-product attention for short sequences (`attention(q, k, v)`, forward and backward). No mask, dropout or causal mode.

The kernels take `q`, `k`, `v` of shape (B, heads, N, 64): 64 channels per head, a multiple of 8 queries, 64, 128, 256 or 384 keys, fp32, bf16 or fp16, on an Apple Silicon GPU. Anything else goes to
PyTorch's `scaled_dot_product_attention`. The ops are opaque to autograd except through `attention`; the shader is compiled once per dtype and key length, independently of `torch.compile`."""

from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

from zoo.kernels.mps._common import APPLE_SILICON, compile_metal

_TYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


@cache
def _shader(dtype: torch.dtype, keys: int):
    return compile_metal(Path(__file__).with_name("attention.metal"), f"#define Scalar {_TYPES[dtype]}\n#define KEYS {keys}\n")


def _output(x):
    # The following projection flattens the heads into the channel axis.
    return torch.empty_like(x.transpose(1, 2), memory_format=torch.contiguous_format).transpose(1, 2)


def _args(q, k, v):
    # torch.mps passes lists of Python integers as 64-bit values.
    return [q.size(2), q.size(1), *q.stride()[:3], *k.stride()[:3], *v.stride()[:3]]


def _threads(x):
    batch, heads, rows, _ = x.shape
    return batch * heads * (rows // 8) * 32  # one 32-lane SIMD group per eight rows


def _buffers(q, k):
    return _output(q), q.new_empty((*q.shape[:3], k.size(2)), dtype=torch.float32)


@torch.library.custom_op("zoo::metal_attention", mutates_args=(), device_types="mps")
def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out, p = _buffers(q, k)
    lib = _shader(q.dtype, k.size(2))
    lib.attention(q, k, v, out, p, _args(q, k, v), threads=_threads(q), group_size=32)
    return out, p


@_forward.register_fake
def _(q, k, v):
    return _buffers(q, k)


@torch.library.custom_op("zoo::metal_attention_grad", mutates_args=(), device_types="mps")
def _backward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p: torch.Tensor,
              grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _shader(q.dtype, k.size(2))
    g = grad.transpose(1, 2).contiguous()
    dq, dk, dv = _output(q), _output(k), _output(v)
    ds = torch.empty_like(p)
    args = _args(q, k, v)
    lib.query_grad(g, k, v, p, dq, ds, args, threads=_threads(q), group_size=32)
    lib.kv_grad(q, g, p, ds, dk, dv, args, threads=_threads(k), group_size=32)
    return dq, dk, dv


@_backward.register_fake
def _(q, k, v, p, grad):
    return _output(q), _output(k), _output(v)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        out, p = _forward(q, k, v)
        ctx.save_for_backward(q, k, v, p)
        return out

    @staticmethod
    def backward(ctx, grad):
        return _backward(*ctx.saved_tensors, grad)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Use native SDPA outside the kernel's shape and device contract."""
    if (
        APPLE_SILICON and q.is_mps and q.device == k.device == v.device
        and q.dtype in _TYPES and q.dtype == k.dtype == v.dtype
        and q.ndim == k.ndim == 4 and k.shape == v.shape and q.shape[:2] == k.shape[:2]
        and q.size(-1) == k.size(-1) == 64 and q.numel() > 0
        and q.size(2) % 8 == 0 and k.size(2) in (64, 128, 256, 384)
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    ):
        return _Attention.apply(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)
