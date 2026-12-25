"""Value embeddings: every other layer's attention values get a second, token-conditioned part, looked up from the token ids and
gated per head by the layer's input."""

from __future__ import annotations

import torch
from torch import nn


def param_count(dim: int, n_layers: int, n_heads: int, vocab_size: int) -> int:
    """Number of value-embedding and gate parameters without allocating them."""
    layers = (n_layers + 1) // 2
    return layers * (vocab_size * dim + min(32, dim) * n_heads)


class ValueEmbeddings(nn.Module):
    """A separate token table and per-head gate on every other layer, ending at the last."""

    def __init__(self, dim: int, n_layers: int, n_heads: int, vocab_size: int):
        super().__init__()
        self.n_layers, self.n_heads, self.head_dim = n_layers, n_heads, dim // n_heads
        self.gate_dim = min(32, dim)
        layers = range((n_layers - 1) % 2, n_layers, 2)
        self.embeddings = nn.ModuleDict({str(i): nn.Embedding(vocab_size, dim) for i in layers})
        self.gates = nn.ModuleDict({key: nn.Linear(self.gate_dim, n_heads, bias=False) for key in self.embeddings})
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
