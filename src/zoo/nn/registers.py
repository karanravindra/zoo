"""Learned register tokens in the input stream (Darcet et al. 2023, https://arxiv.org/abs/2309.16588): a prefix and, with `every`,
a group after every `every` text tokens.

The prefix belongs to the initial document. Interleaved registers belong to
the document of the preceding token, including when that token is EOT (EOT
starts the next document under `zoo.nn.masks.build_masks`' convention).
Registers never introduce document boundaries themselves. Thus a prefix is
not shared across later documents, and no slot carries information across an
EOT boundary when document masking is enabled.
"""

from __future__ import annotations

import torch
from torch import nn


def expanded_length(length: int, count: int, every: int = 0) -> int:
    """The length of a full sequence of `length` text tokens once the registers are in it (FP8 callers must align this length)."""
    return length + count * (1 + (length // every if every else 0)) if count else length


class Registers(nn.Module):
    def __init__(self, dim: int, count: int, every: int = 0, *, eot_id: int = 0):
        super().__init__()
        if count < 0 or every < 0:
            raise ValueError("count and every must be nonnegative")
        self.count, self.every, self.eot_id = count, every, eot_id
        self.weight = nn.Parameter(torch.empty(count, dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x, idx, cache=None):
        """Expand a text chunk and return positions to use for next-token logits.

        ``cache`` is the first layer's cache dictionary, not the layer list.
        Its text counter is independent of the model's expanded-position counter.
        Each text token reads out from its final following register, if any.
        """
        length = idx.shape[1]
        start = cache.get("register_text_count", 0) if cache is not None else 0
        if cache is not None:
            cache["register_text_count"] = start + length
        if not self.count:
            return x, idx, torch.arange(length, device=idx.device)

        prefix = start == 0 and (cache is None or not cache.get("register_prefix_added", False))
        if prefix:
            if cache is not None:
                cache["register_prefix_added"] = True

        text = torch.arange(length, device=idx.device)
        prefix_length = self.count if prefix else 0
        if self.every:
            preceding = (start + text) // self.every - start // self.every
            text_positions = prefix_length + text + self.count * preceding
            readout = text_positions + self.count * ((start + text + 1) % self.every == 0).long()
            n_slots = (start + length) // self.every - start // self.every
        else:
            text_positions = prefix_length + text
            readout = text_positions
            n_slots = 0
        size = prefix_length + length + self.count * n_slots

        # Mark text positions, then enumerate register positions in stream order.
        is_text = torch.zeros(size, dtype=torch.bool, device=idx.device).scatter(0, text_positions, True)
        text_count = is_text.long().cumsum(0)
        register_index = (torch.arange(size, device=idx.device) - text_count) % self.count
        source_index = torch.where(is_text, (text_count - 1).clamp_min(0), length + register_index)
        slots = self.weight.to(dtype=x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
        expanded_x = torch.cat((x, slots), dim=1).index_select(1, source_index)

        # This is a non-EOT marker, not a vocabulary lookup.
        marker = -1 if self.eot_id != -1 else -2
        expanded_idx = idx.new_full((idx.shape[0], size), marker).index_copy(1, text_positions, idx)
        return expanded_x, expanded_idx, readout
