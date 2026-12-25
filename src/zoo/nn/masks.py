"""Causal attention masks, optionally limited to a sliding window and to each token's own document (an end-of-text token opens
the next one).

`causal_mask` states the rule as a predicate and lets FlexAttention
(https://pytorch.org/docs/stable/nn.attention.flex_attention.html) find the blocks to skip. `build_masks` gives the same
document masks without a dense token-by-token mask on CUDA: it builds conservative 128-token block occupancy from document
endpoints. False-positive blocks are harmless: FlexAttention applies mask_mod to every block. It deliberately does not
mark any blocks as full.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


def causal_mask(idx: torch.Tensor, eot_id: int, window: int = 0, docs: bool = False, prefix: int = 0) -> BlockMask | torch.Tensor:
    """Causal attention, optionally limited to the last `window` tokens and/or to the token's own document: a
    FlexAttention BlockMask on CUDA, the same mask as a dense boolean (B, 1, T, T) tensor elsewhere (FlexAttention
    is only fast compiled, and has no CPU backward). The first `prefix` positions stay visible beyond the window.

    With `docs`: an end-of-text token (`eot_id`) closes a document as a target, but as an input it starts the next one (that is
    how generation begins), so it opens the new document here. Tokens before the first end-of-text of a window form
    a document whose beginning is out of view. Built inside a model's `forward`, so under `compile` it is part of the graph."""
    doc = (idx == eot_id).cumsum(1) if docs or prefix else None

    def mask_mod(b, h, q_idx, kv_idx):
        keep = q_idx >= kv_idx
        if doc is not None:
            q_doc = doc[b, q_idx.clamp(max=idx.shape[1] - 1)]
            kv_doc = doc[b, kv_idx.clamp(max=idx.shape[1] - 1)]
        if window:
            in_window = q_idx - kv_idx < window
            if prefix:
                in_window = in_window | ((kv_idx < prefix) & (q_doc == kv_doc))
            keep = keep & in_window
        if docs:
            keep = keep & (q_doc == kv_doc)
        return keep & (q_idx < idx.shape[1]) & (kv_idx < idx.shape[1])

    b, t = idx.shape
    if idx.device.type == "cuda":
        from torch.nn.attention.flex_attention import create_block_mask

        return create_block_mask(mask_mod, b, 1, t, t, device=idx.device)
    rows, pos = torch.arange(b, device=idx.device), torch.arange(t, device=idx.device)
    return mask_mod(rows[:, None, None], 0, pos[None, :, None], pos[None, None, :])[:, None]


def build_masks(idx: torch.Tensor, eot_id: int, window: int | None, prefix: int = 0):
    """Return global and optional local document-causal masks for (B, T) ids.

    CUDA returns FlexAttention BlockMasks; other devices return boolean SDPA
    masks. An EOT input belongs to the document it starts. ``window`` counts
    the query token itself and must be positive when provided.
    """
    if idx.ndim != 2 or idx.shape[1] == 0:
        raise ValueError("idx must have shape (batch, nonzero sequence length)")
    if window is not None and window <= 0:
        raise ValueError("window must be positive")
    if prefix < 0:
        raise ValueError("prefix must be nonnegative")

    b, t = idx.shape
    doc = (idx == eot_id).cumsum(dim=1)

    def predicate(batch, head, query, key, width):
        # FlexAttention may evaluate padded positions in the last block.
        q = query.clamp(max=t - 1)
        k = key.clamp(max=t - 1)
        keep = (query >= key) & (doc[batch, q] == doc[batch, k])
        if width is not None:
            keep = keep & ((query - key < width) | (key < prefix))
        return keep & (query < t) & (key < t)

    if idx.device.type != "cuda":
        rows = torch.arange(b, device=idx.device)[:, None, None]
        pos = torch.arange(t, device=idx.device)
        q, k = pos[None, :, None], pos[None, None, :]
        global_mask = predicate(rows, 0, q, k, None)[:, None]
        local_mask = None if window is None else predicate(rows, 0, q, k, window)[:, None]
        return global_mask, local_mask

    from torch.nn.attention.flex_attention import BlockMask

    block = 128
    starts = torch.arange(0, t, block, device=idx.device)
    ends = (starts + block - 1).clamp(max=t - 1)
    first, last = doc[:, starts], doc[:, ends]
    # Documents are monotonically numbered. Endpoint range overlap is a
    # necessary condition for any pair to be in the same document.
    overlap = (first[:, :, None] <= last[:, None, :]) & (last[:, :, None] >= first[:, None, :])
    causal = ends[:, None] >= starts[None, :]

    def make(width):
        occupied = overlap & causal
        if width is not None:
            occupied = occupied & ((starts[:, None] - ends[None, :] < width) | (starts[None, :] < prefix))
        counts = occupied.sum(-1, dtype=torch.int32)[:, None, :]
        # Valid entries first, in increasing key-block order. Trailing entries
        # are ignored according to counts.
        indices = torch.argsort((~occupied).to(torch.int32), dim=-1, stable=True).to(torch.int32)[:, None]

        def mask_mod(batch, head, query, key):
            return predicate(batch, head, query, key, width)

        return BlockMask.from_kv_blocks(counts, indices, BLOCK_SIZE=block, mask_mod=mask_mod, seq_lengths=(t, t))

    return make(None), None if window is None else make(window)
