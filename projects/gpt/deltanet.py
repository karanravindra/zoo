"""Chunk-parallel gated delta-rule sequence mixer."""

import torch
from torch import nn
from torch.nn import functional as F


def param_count(cfg):
    """Number of trainable parameters in one layer, without constructing it."""
    return 5 * cfg.dim**2 + 2 * cfg.dim * cfg.n_heads + cfg.head_dim


class GatedDeltaNet(nn.Module):
    """A recurrent delta-rule mixer. A reset clears state *before* that token.

    Passing a cache dict reads and updates its ``state`` entry (B, H, K, V).
    Without a cache, the initial state is zero and no state is retained.
    """

    chunk_size = 64

    def __init__(self, cfg):
        super().__init__()
        self.dim, self.n_heads, self.head_dim = cfg.dim, cfg.n_heads, cfg.head_dim
        if self.dim != self.n_heads * self.head_dim:
            raise ValueError("dim must equal n_heads * head_dim")
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.gate_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.beta_proj = nn.Linear(self.dim, self.n_heads, bias=False)
        self.decay_proj = nn.Linear(self.dim, self.n_heads, bias=False)
        self.out_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, x, reset=None, cache=None):
        b, t, _ = x.shape
        h, d = self.n_heads, self.head_dim
        q = self.q_proj(x).view(b, t, h, d).transpose(1, 2)
        k = self.k_proj(x).view(b, t, h, d).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, d).transpose(1, 2)
        beta = self.beta_proj(x).transpose(1, 2)
        decay = self.decay_proj(x).transpose(1, 2)
        gate = self.gate_proj(x)
        if reset is not None and (reset.shape != (b, t) or reset.dtype != torch.bool):
            raise ValueError("reset must be bool[B, T]")

        # The solve and recurrent state stay in fp32 even under mixed precision.
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = F.normalize(q.float(), dim=-1)
            k = F.normalize(k.float(), dim=-1)
            v = v.float()
            beta = beta.float().sigmoid()
            log_decay = -F.softplus(decay.float())
            state = cache.get("state") if cache is not None else None
            if state is None:
                state = q.new_zeros(b, h, d, d)
            else:
                state = state.float()
            outputs = []
            for start in range(0, t, self.chunk_size):
                end = min(start + self.chunk_size, t)
                qc, kc, vc = q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]
                bc, dc = beta[:, :, start:end], log_decay[:, :, start:end]
                n = end - start
                cumulative = dc.cumsum(-1)
                pos = torch.arange(n, device=x.device)
                lower = pos[:, None] >= pos[None, :]
                if reset is None:
                    same = lower
                    from_start = torch.ones((b, 1, n), dtype=torch.bool, device=x.device)
                else:
                    segments = reset[:, start:end].long().cumsum(-1)
                    same = (segments[:, None, :, None] == segments[:, None, None, :]) & lower
                    from_start = (segments == 0)[:, None, :]
                # Clamp masked upper-triangular differences before exp to prevent overflow.
                weights = (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)).clamp(max=0).exp() * same
                incoming = cumulative.exp() * from_start
                kk = kc @ kc.transpose(-1, -2)
                strict = pos[:, None] > pos[None, :]
                matrix = (bc.unsqueeze(-1) * weights * kk).masked_fill(~strict, 0)
                matrix = matrix + torch.eye(n, device=x.device, dtype=matrix.dtype)
                prior = (kc @ state) * incoming.unsqueeze(-1)
                rhs = bc.unsqueeze(-1) * (vc - prior)
                updates = torch.linalg.solve_triangular(matrix, rhs, upper=False, unitriangular=True)
                out = (qc @ state) * incoming.unsqueeze(-1)
                out = out + ((qc @ kc.transpose(-1, -2)) * weights) @ updates
                outputs.append(out)
                state = state * incoming[..., -1, None, None] + kc.transpose(-1, -2) @ (
                    weights[..., -1, :, None] * updates
                )
            if cache is not None:
                cache["state"] = state
            y = torch.cat(outputs, dim=2) if outputs else q
        y = self.out_norm(y.to(x.dtype)).transpose(1, 2).reshape(b, t, self.dim)
        return self.out_proj(y * F.silu(gate))
