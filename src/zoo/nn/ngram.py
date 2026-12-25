"""Causal hashed n-gram features for the input embedding stream, and token smearing (mixing in the previous token's embedding)."""

from __future__ import annotations

import torch
from torch import nn


def param_count(dim: int, order: int, buckets: int, smear: bool = False) -> int:
    """Number of parameters added by n-grams and the optional smear."""
    ngrams = (order - 1) * (buckets * dim + 1) if order else 0
    return ngrams + int(smear)


class NgramEmbedding(nn.Module):
    """Add gated hashes of complete suffixes and, optionally, the previous input.

    With `doc_mask`, EOT starts a new document, as in `zoo.nn.masks`. Incomplete
    suffixes contribute nothing rather than hashing a padded token. A generation
    cache keeps only the inputs needed for the next call.
    """

    def __init__(self, dim: int, order: int = 0, buckets: int = 4096, *, smear: bool = False, eot_id: int = 0, doc_mask: bool = False):
        super().__init__()
        if order not in (0, 2, 3, 4):
            raise ValueError("order must be 0, 2, 3 or 4")
        if order and buckets <= 0:
            raise ValueError("buckets must be positive")
        self.order, self.buckets, self.eot_id, self.doc_mask = order, buckets, eot_id, doc_mask
        self.tables = nn.ModuleList(nn.Embedding(buckets, dim) for _ in range(max(order - 1, 0)))
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.02)
        self.gates = nn.ParameterList(nn.Parameter(torch.tensor(-2.0)) for _ in self.tables)
        self.smear_gate = nn.Parameter(torch.tensor(-2.0)) if smear else None

    def forward(self, x, idx, cache=None):
        if not self.tables and self.smear_gate is None:
            return x
        t = idx.shape[1]
        if t == 0:
            return x
        history = cache.get("ngram_ids") if cache is not None else None
        ids = torch.cat((history, idx), dim=1) if history is not None else idx
        out = x
        for n, (table, gate) in enumerate(zip(self.tables, self.gates), start=2):
            # Align all suffix positions with this call's output positions.
            available = min(t, max(ids.shape[1] - n + 1, 0))
            if not available:
                continue
            start = ids.shape[1] - available
            h = torch.zeros_like(ids[:, start:])
            valid = torch.ones_like(h, dtype=torch.bool)
            for offset in range(n - 1, -1, -1):
                token = ids[:, start - offset:ids.shape[1] - offset]
                h = (h * 1009 + token) % self.buckets
                if self.doc_mask and offset < n - 1:
                    valid = valid & (token != self.eot_id)
            addition = table(h) * valid.unsqueeze(-1) * gate.sigmoid()
            if available < t:
                addition = torch.cat((x.new_zeros(x.shape[0], t - available, x.shape[2]), addition), dim=1)
            out = out + addition
        if self.smear_gate is not None:
            prev = cache.get("ngram_x") if cache is not None else None
            xs = torch.cat((prev, x), dim=1) if prev is not None else x
            available = min(t, xs.shape[1] - 1)
            if available:
                previous = xs[:, xs.shape[1] - available - 1:-1]
                if self.doc_mask:
                    previous = previous * (idx[:, -available:] != self.eot_id).unsqueeze(-1)
                if available < t:
                    previous = torch.cat((x.new_zeros(x.shape[0], t - available, x.shape[2]), previous), dim=1)
                out = out + self.smear_gate.sigmoid() * previous
        if cache is not None:
            keep = max(self.order - 1, int(self.smear_gate is not None))
            cache["ngram_ids"] = ids[:, -keep:]
            if self.smear_gate is not None:
                cache["ngram_x"] = x[:, -1:]
        return out
