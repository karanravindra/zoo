"""Token-conditioned value embeddings for alternating attention layers."""

import torch
from torch import nn


def param_count(cfg) -> int:
    """Number of value-embedding and gate parameters without allocating them."""
    if not getattr(cfg, "value_embeddings", False):
        return 0
    layers = (cfg.n_layers + 1) // 2
    return layers * (cfg.vocab_size * cfg.dim + min(32, cfg.dim) * cfg.n_heads)


class ValueEmbeddings(nn.Module):
    """A separate token table and per-head gate on every other layer, ending at the last."""

    def __init__(self, cfg):
        super().__init__()
        self.n_layers = cfg.n_layers
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.gate_dim = min(32, cfg.dim)
        layers = range((cfg.n_layers - 1) % 2, cfg.n_layers, 2) if getattr(cfg, "value_embeddings", False) else ()
        self.embeddings = nn.ModuleDict({str(i): nn.Embedding(cfg.vocab_size, cfg.dim) for i in layers})
        self.gates = nn.ModuleDict({key: nn.Linear(self.gate_dim, cfg.n_heads, bias=False) for key in self.embeddings})
        for embedding in self.embeddings.values():
            nn.init.uniform_(embedding.weight, -0.1, 0.1)
        for gate in self.gates.values():
            nn.init.zeros_(gate.weight)

    def forward(self, idx: torch.Tensor, x: torch.Tensor, layer_index: int) -> torch.Tensor | None:
        key = str(layer_index)
        if key not in self.embeddings:
            return None
        b, t = idx.shape
        gate = 2 * torch.sigmoid(self.gates[key](x[..., :self.gate_dim]))
        value = self.embeddings[key](idx).to(gate.dtype).view(b, t, self.n_heads, self.head_dim)
        return (value * gate.unsqueeze(-1)).transpose(1, 2)
