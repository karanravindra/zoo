"""Causal hashed n-gram features for the input embedding stream."""

import torch
from torch import nn


def param_count(cfg) -> int:
    """Number of parameters added by n-grams and the optional smear."""
    order = getattr(cfg, "ngram_order", 0)
    ngrams = (order - 1) * (cfg.ngram_buckets * cfg.dim + 1) if order else 0
    return ngrams + int(getattr(cfg, "smear", False))


class NgramEmbedding(nn.Module):
    """Add gated hashes of complete suffixes and, optionally, the previous input.

    EOT starts a new document, as in attention_mask.py. Incomplete suffixes
    contribute nothing rather than hashing a padded token. A generation cache
    keeps only the inputs needed for the next call.
    """

    def __init__(self, cfg):
        super().__init__()
        self.order = getattr(cfg, "ngram_order", 0)
        if self.order not in (0, 2, 3, 4):
            raise ValueError("ngram_order must be 0, 2, 3 or 4")
        self.buckets = getattr(cfg, "ngram_buckets", 0)
        if self.order and self.buckets <= 0:
            raise ValueError("ngram_buckets must be positive")
        self.cfg = cfg
        self.eot_id = cfg.eot_id
        self.tables = nn.ModuleList(nn.Embedding(self.buckets, cfg.dim) for _ in range(max(self.order - 1, 0)))
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.02)
        self.gates = nn.ParameterList(nn.Parameter(torch.tensor(-2.0)) for _ in self.tables)
        self.smear_gate = nn.Parameter(torch.tensor(-2.0)) if getattr(cfg, "smear", False) else None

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
                if self.cfg.doc_mask and offset < n - 1:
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
                if self.cfg.doc_mask:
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
