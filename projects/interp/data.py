"""Token windows of a gpt corpus (the shards `projects/gpt` prepared), for running the frozen model over."""

from __future__ import annotations

import lightning as L
import numpy as np
import torch
from config import Config
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from zoo.data.text import Shards
from zoo.paths import DATA_ROOT


def corpus_dir(gpt_cfg: dict):
    """The encoded corpus (train/, validation/) of the first source of the gpt run's mix, at its tokenizer and vocabulary."""
    source = gpt_cfg["mix"].split(",")[0].split("=")[0].strip()
    return DATA_ROOT / "gpt" / "tokens" / f"{gpt_cfg['tokenizer']}-{gpt_cfg['vocab_size']}" / source


class RandomWindows(IterableDataset):
    """Endless random windows of `block + 1` tokens (the extra one is the last target)."""

    def __init__(self, split_dir, block: int, seed: int):
        self.dir, self.block, self.seed = split_dir, block, seed

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0))
        tokens = Shards(self.dir)
        while True:
            i = int(rng.integers(len(tokens) - self.block - 1))
            yield torch.from_numpy(tokens[i : i + self.block + 1].astype(np.int64))


class FixedWindows(Dataset):
    """`n` evenly spaced windows, the same in every run."""

    def __init__(self, split_dir, block: int, n: int):
        self.tokens, self.block = Shards(split_dir), block
        self.starts = np.linspace(0, len(self.tokens) - block - 1, n).astype(int)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> torch.Tensor:
        s = int(self.starts[i])
        return torch.from_numpy(self.tokens[s : s + self.block + 1].astype(np.int64))


class CorpusData(L.LightningDataModule):
    def __init__(self, cfg: Config, gpt_cfg: dict):
        super().__init__()
        self.cfg, self.root = cfg, corpus_dir(gpt_cfg)

    def train_dataloader(self) -> DataLoader:
        n = self.cfg.num_workers
        ds = RandomWindows(self.root / "train", self.cfg.block_size, self.cfg.seed)
        return DataLoader(ds, batch_size=self.cfg.batch_size, num_workers=n, persistent_workers=n > 0, pin_memory=torch.cuda.is_available())

    def val_dataloader(self) -> DataLoader:
        ds = FixedWindows(self.root / "validation", self.cfg.block_size, self.cfg.val_windows)
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False, pin_memory=torch.cuda.is_available())
