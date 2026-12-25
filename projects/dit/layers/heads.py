"""Which kernels run the tokenizer's refine head (`--refine-impl`). The heads themselves are `zoo.nn.image.refine_head` and `spatial_head`."""

from __future__ import annotations

import torch
import torch.nn as nn


def refined(img: torch.Tensor, head: nn.Sequential, impl: str, training: bool) -> torch.Tensor:
    """`img + head(img)` (the refine head, `--refine-width`) by `impl`: `cudnn` the layers as they are; `triton` the fused kernels of `kernels/refine.py` (an error in training where they cannot run: scoring and sampling run in fp32 and fall back); `auto` the kernels
    where they can run. `kernels.refine` imports Triton, so it is imported only for a bf16 or fp16 CUDA image."""
    if impl != "cudnn" and img.is_cuda and img.dtype in (torch.bfloat16, torch.float16):
        from kernels import refine

        if refine.usable(img, head):
            return refine.refine_triton(img, head)
    if impl == "triton" and training:
        raise ValueError(f"--refine-impl triton needs a bf16 or fp16 CUDA image and a refine width of 16, 32 or 64 (got {img.dtype} on {img.device.type})")
    return img + head(img)
