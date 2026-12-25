"""Document-aware attention masks without a dense token-by-token CUDA mask.

The CUDA path builds conservative 128-token block occupancy from document
endpoints. False-positive blocks are harmless: FlexAttention applies mask_mod
to every block. It deliberately does not mark any blocks as full.
"""

import torch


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
