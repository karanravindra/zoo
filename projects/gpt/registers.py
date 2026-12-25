"""Learned register tokens for the GPT input stream.

The prefix belongs to the initial document. Interleaved registers belong to
the document of the preceding token, including when that token is EOT (EOT
starts the next document under attention_mask.build_masks' convention).
Registers never introduce document boundaries themselves. Thus a prefix is
not shared across later documents, and no slot carries information across an
EOT boundary when document masking is enabled.
"""

import torch
from torch import nn


def expanded_length(cfg, length: int) -> int:
    """Expanded length for a full sequence; FP8 callers must align this length."""
    count = cfg.register_count
    every = cfg.register_every
    return length + count * (1 + (length // every if every else 0)) if count else length


class Registers(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.register_count < 0 or cfg.register_every < 0:
            raise ValueError("register_count and register_every must be nonnegative")
        self.count = cfg.register_count
        self.every = cfg.register_every
        self.eot_id = cfg.eot_id
        self.weight = nn.Parameter(torch.empty(self.count, cfg.dim))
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
