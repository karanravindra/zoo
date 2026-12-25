"""Muon with its orthogonalisation in Metal (`MetalMuon`)."""

from pathlib import Path

import torch

from zoo.kernels.mps._common import compile_metal
from zoo.training.optim import BatchedMuon, newton_schulz_


class MetalMuon(BatchedMuon):
    """`zoo.training.BatchedMuon` with the Newton-Schulz iteration of some shapes as a Metal kernel: same parameter buckets, momentum and state format, so checkpoints interchange.

    The kernel takes a stack of bf16 matrices on an Apple Silicon GPU with one side 128 and the other 128, 256 or 384; other shapes run `newton_schulz_` in PyTorch."""

    @staticmethod
    def _orthogonalize(x, ns_coefficients, ns_steps, eps):
        batch, rows, cols = x.shape
        if not (x.is_mps and x.dtype == torch.bfloat16 and min(rows, cols) == 128 and max(rows, cols) in (128, 256, 384)):
            return newton_schulz_(x, ns_coefficients, ns_steps, eps)
        lib = compile_metal(Path(__file__).with_name("muon.metal"))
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
