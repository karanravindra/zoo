"""The pretraining `LightningDataModule`: shuffled windows of a mix of sources, and one validation loader per source. Apart from `data.py` so that
the commands that need no Lightning (`eval`, ...) do not import it."""

from __future__ import annotations

import lightning as L
import numpy as np
import torch
from config import Config
from data import MixWindows, PermSampler, Windows, corpus_root, load_meta, val_window_ids
from torch.utils.data import DataLoader, Subset


class GPTData(L.LightningDataModule):
    def __init__(self, cfg: Config, seen: np.ndarray | None = None):
        super().__init__()
        self.cfg = cfg
        self.seen = seen  # windows (positions in the mix plan) an earlier run consumed (a resumed run skips them)
        self.weights = cfg.mix_weights
        self.roots = {s: corpus_root(cfg, s) for s in self.weights}
        self.val_roots = {s: corpus_root(cfg, s) for s in cfg.val_names}

    def prepare_data(self) -> None:
        for root in self.roots.values():
            load_meta(root, "train")  # fails with the commands to run if a source is not encoded
        for root in self.val_roots.values():
            load_meta(root, "validation")

    def setup(self, stage: str | None = None) -> None:
        bs = self.cfg.block_size
        self.train_ds = MixWindows(self.roots, self.weights, bs, self.cfg.seed)
        vals = [Windows(root / "validation", bs) for root in self.val_roots.values()]
        self.val_ds = [Subset(v, val_window_ids(len(v), bs, self.cfg.val_tokens)) for v in vals]

    def train_dataloader(self) -> DataLoader:
        n = self.cfg.num_workers
        return DataLoader(self.train_ds, batch_size=self.cfg.batch_size, sampler=PermSampler(len(self.train_ds), self.cfg.seed, self.seen), drop_last=True, num_workers=n, persistent_workers=n > 0, pin_memory=torch.cuda.is_available())

    def val_dataloader(self) -> list[DataLoader]:
        n = min(2, self.cfg.num_workers)
        return [DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=n, persistent_workers=n > 0, pin_memory=torch.cuda.is_available()) for ds in self.val_ds]
