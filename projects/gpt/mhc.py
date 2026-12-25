"""Token-local manifold-constrained hyperconnections."""

import torch
from torch import nn
from torch.nn import functional as F


def param_count(cfg):
    """Number of learned parameters in one hyperconnection."""
    streams = cfg.mhc_streams
    outputs = streams * streams + 2 * streams
    return (streams * cfg.dim + 1) * outputs


class HyperConnection(nn.Module):
    """Read a branch input and write its output back to residual streams.

    Routing is computed independently at each batch and sequence position.
    The residual matrix uses rows for output streams and columns for inputs.
    """

    def __init__(self, cfg):
        super().__init__()
        self.streams = cfg.mhc_streams
        self.dim = cfg.dim
        self.iters = cfg.mhc_iters
        self.eps = cfg.norm_eps
        if self.streams < 1 or self.iters < 1:
            raise ValueError("mhc_streams and mhc_iters must be positive")
        n = self.streams
        # Parameters rather than nn.Linear: Llama.apply(_init) initializes
        # Linear modules and must not overwrite this specialized initialization.
        self.weight = nn.Parameter(torch.zeros(n * n + 2 * n, n * self.dim))
        self.bias = nn.Parameter(torch.zeros(n * n + 2 * n))
        with torch.no_grad():
            if n > 1:
                self.bias[n : 2 * n].copy_(torch.linspace(-0.05, 0.05, n))
            self.bias[2 * n :].view(n, n).diagonal().fill_(4.0)

    def read(self, streams):
        n = self.streams
        if streams.ndim != 4 or streams.shape[-2:] != (n, self.dim):
            raise ValueError("streams must have shape [B, T, mhc_streams, dim]")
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
