"""A pretrained checkpoint as a model to score, without Lightning: importing it takes seconds, and scoring needs only the network, its config and its EMA weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from config import Config
from model import Llama


@dataclass
class ScoringModel:
    net: Llama
    cfg: Config
    tokens_seen: int

    def position_buckets(self) -> list[tuple[int, int]]:
        return self.cfg.position_buckets()


def load_scoring_model(path: Path, device: torch.device | str) -> ScoringModel:
    """The network of a `LitGPT` checkpoint in eval mode on `device`, with the EMA weights applied when the run had `--ema` (what
    `zoo.training.load_module(LitGPT, path)` gives). The file is memory-mapped, so the optimizer state it carries is never read."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = Config.from_dict(ckpt["hyper_parameters"]["cfg"])
    scheduled = cfg.untie_step > 0
    if scheduled and "classifier_untied" not in ckpt:
        raise ValueError("checkpoint lacks an explicit embedding split phase")
    with torch.device(device):
        net = Llama(cfg)
    shadow = ckpt.get("callbacks", {}).get("EMA", {}).get("shadow")
    if shadow is not None:  # the average of the parameters, then the buffers, in `EMA`'s order: the live weights would only be overwritten, so they are not read
        with torch.no_grad():
            tensors = list(net.parameters()) + list(net.buffers())
            torch._foreach_copy_(tensors, [t.to(tensors[0].device) for t in shadow])
    else:
        net.load_state_dict({k.removeprefix("net."): v for k, v in ckpt["state_dict"].items() if k.startswith("net.")})
    if scheduled:
        # Apply EMA while the original parameter order still includes the reserved
        # head, then expose a conventional topology for SFT and future checkpoints.
        untied = bool(ckpt["classifier_untied"])
        cfg.untie_step = 0
        cfg.tie_embeddings = not untied
        net.classifier_untied = untied
        if not untied:
            net.lm_head = None
    return ScoringModel(net.eval(), cfg, ckpt.get("tokens_seen", 0))
