"""The DiT's optimizers: AdamW, or with `--optimizer muon` Muon on the blocks' 2D matrices and AdamW on the rest."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import Config

from zoo.training import JointOptimizer, muon_class


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """`model` is the LightningModule: the blocks' parameters are named `dit.blocks.*`."""
    named = list(model.named_parameters())
    muon = [p for n, p in named if cfg.optimizer == "muon" and p.ndim == 2 and n.startswith("dit.blocks.")]  # torch's Muon takes 2D matrices only: the blocks' linears
    taken = {id(p) for p in muon}
    rest = [p for _, p in named if id(p) not in taken]
    adamw = torch.optim.AdamW(rest, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if not muon:
        opt = adamw
    else:
        muon_cls, impl = muon_class(cfg.muon_impl)
        matrices = muon_cls(muon, lr=cfg.muon_lr or cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.muon_momentum, adjust_lr_fn="match_rms_adamw")
        opt = JointOptimizer([matrices, adamw])
        print(f"Muon ({impl}): {sum(p.numel() for p in muon) / 1e6:.2f}M parameters in {len(muon)} matrices; AdamW: {sum(p.numel() for p in rest) / 1e6:.2f}M")
    return opt
