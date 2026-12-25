"""Manifold-constrained hyperconnections (mHC, Xie et al. 2025, https://arxiv.org/abs/2512.24880): several residual streams in
place of one, mixed by a doubly stochastic matrix that each token computes for itself."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def param_count(dim: int, streams: int) -> int:
    """Number of learned parameters in one hyperconnection."""
    outputs = streams * streams + 2 * streams
    return (streams * dim + 1) * outputs


class HyperConnection(nn.Module):
    """Read a branch input and write its output back to residual streams.

    Routing is computed independently at each batch and sequence position.
    The residual matrix uses rows for output streams and columns for inputs.
    """

    def __init__(self, dim: int, streams: int, *, iters: int = 10, eps: float = 1e-5):
        super().__init__()
        self.streams, self.dim, self.iters, self.eps = streams, dim, iters, eps
        if streams < 1 or iters < 1:
            raise ValueError("streams and iters must be positive")
        n = self.streams
        # Parameters rather than nn.Linear: a model that initializes its Linear
        # modules must not overwrite this specialized initialization.
        self.weight = nn.Parameter(torch.zeros(n * n + 2 * n, n * self.dim))
        self.bias = nn.Parameter(torch.zeros(n * n + 2 * n))
        with torch.no_grad():
            if n > 1:
                self.bias[n : 2 * n].copy_(torch.linspace(-0.05, 0.05, n))
            self.bias[2 * n :].view(n, n).diagonal().fill_(4.0)

    def read(self, streams):
        n = self.streams
        if streams.ndim != 4 or streams.shape[-2:] != (n, self.dim):
            raise ValueError("streams must have shape [B, T, streams, dim]")
        flat = streams.flatten(-2)
        logits = F.linear(F.rms_norm(flat, (n * self.dim,), eps=self.eps), self.weight, self.bias)
        pre, post, residual = logits.split((n, n, n * n), dim=-1)
        # Normalize in log space in fp32, even under mixed precision autocast.
        pre = pre.float().softmax(dim=-1)
        post = 2 * post.float().sigmoid()
        residual = residual.float().unflatten(-1, (n, n))
        for _ in range(self.iters):
            residual = residual - residual.logsumexp(dim=-1, keepdim=True)
            residual = residual - residual.logsumexp(dim=-2, keepdim=True)
        residual = residual.exp()
        branch_input = (streams * pre.to(streams.dtype).unsqueeze(-1)).sum(dim=-2)
        return branch_input, (post, residual)

    def write(self, streams, branch_output, routing):
        post, residual = routing
        # Autocast would otherwise downcast even float32 residual streams.
        with torch.autocast(device_type=streams.device.type, enabled=False):
            mixed = torch.matmul(residual.to(streams.dtype), streams)
            return mixed + post.to(streams.dtype).unsqueeze(-1) * branch_output.to(streams.dtype).unsqueeze(-2)
