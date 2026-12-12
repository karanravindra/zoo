"""GPT data: token-shard corpora from `prepare`, served as fixed-length windows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gigatoken as gt
import lightning as L
import numpy as np
import torch
from config import VAL_ALIGN, Config
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from zoo.artifacts import current_build
from zoo.data.text import Shards
from zoo.paths import DATA_ROOT

EOT = "<|endoftext|>"  # a document ends with it as a target, and it starts the next one as an input
IM_START = "<|im_start|>"  # chat markers, reserved now so the base model's vocabulary already has them for SFT
IM_END = "<|im_end|>"
SPECIALS = [EOT, IM_START, IM_END]  # ids 256, 257, 258


def corpus_root(dataset: str) -> Path:
    return DATA_ROOT / "gpt" / dataset


def corpus_dir(dataset: str) -> Path:
    return current_build(corpus_root(dataset))


def checkpoint_corpus(cfg: Config) -> Path:
    root = corpus_root(cfg.dataset)
    if cfg.corpus_build is not None:
        return root / cfg.corpus_build
    return root if (root / "tokenizer.json").is_file() else current_build(root)


def load_meta(dataset: str, split: str, *, root: Path | None = None) -> dict:
    path = (root if root is not None else corpus_dir(dataset)) / split / "meta.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run `uv run projects/gpt/cli.py prepare --dataset {dataset}` first")
    return json.loads(path.read_text())


def load_tokenizer(dataset: str, *, root: Path | None = None) -> gt.Tokenizer:
    """The tokenizer of a corpus build. A checkpoint pins the build it trained on, which may exist only on the training
    machine; builds of one dataset share a tokenizer (a resume requires it), so when `root` has none the dataset's
    current build supplies it."""
    path = (root if root is not None else corpus_dir(dataset)) / "tokenizer.json"
    if not path.is_file() and root is not None:
        fallback = corpus_dir(dataset) / "tokenizer.json"
        print(f"warning: {path} does not exist: using the current build's tokenizer {fallback}", file=sys.stderr)
        path = fallback
    return gt.Tokenizer(path)


class Windows(Dataset):
    """Consecutive windows of `block_size + 1` tokens (adjacent windows share one token, so every token is a target once).

    Item `i` is the int64 tensor `tokens[i * block_size : (i + 1) * block_size + 1]`; the module splits it into inputs
    and targets. Shuffling is the sampler's job. The shards are opened lazily, in each DataLoader worker."""

    def __init__(self, split_dir: Path, block_size: int) -> None:
        self.dir, self.block_size = split_dir, block_size
        self._tokens: Shards | None = None
        self.n = (len(self.tokens) - 1) // block_size
        if self.n < 1:
            raise ValueError(f"{split_dir}: too few tokens for block_size {block_size}")

    @property
    def tokens(self) -> Shards:
        if self._tokens is None:
            self._tokens = Shards(self.dir)
        return self._tokens

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        start = i * self.block_size
        return torch.from_numpy(self.tokens[start : start + self.block_size + 1].astype(np.int64))


def val_window_ids(n_windows: int, block_size: int, val_tokens: int) -> list[int]:
    """The windows of the validation split that `val/loss` is measured on: evenly spaced, the same in every run.

    The count depends on `val_tokens` only, and is a multiple of VAL_ALIGN so that no micro-batch size leaves a short
    last batch (a new shape to compile)."""
    n = min(n_windows, max(VAL_ALIGN, val_tokens // block_size // VAL_ALIGN * VAL_ALIGN))
    return np.linspace(0, n_windows - 1, n).astype(int).tolist()


def stage_order(n: int, seed: int, seen: np.ndarray) -> np.ndarray:
    """The windows of an `n`-window corpus that are not in `seen`, in a fixed random order given by `seed`. With nothing
    seen this is `randperm(n)`, the order every run had before runs could be extended."""
    rest = np.setdiff1d(np.arange(n), seen) if len(seen) else np.arange(n)
    return rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(seed)).numpy()]


def consumed(stages: list[dict]) -> np.ndarray:
    """The windows a run has trained on, from its `data_order` stages: each is `{n, seed, count}`, the first `count`
    windows of `stage_order(n, seed, seen so far)`. A run that continues an earlier one (on the same corpus, or on a longer
    one that starts with it) adds a stage, so a chain of extensions never repeats a window."""
    seen = np.empty(0, dtype=np.int64)
    for st in stages:
        seen = np.union1d(seen, stage_order(st["n"], st["seed"], seen)[: st["count"]])
    return seen


class PermSampler(Sampler):
    """The training order: a fixed random order of the windows not in `seen`, given by `seed` (epoch k uses seed + k and
    covers every window), so a resumed run continues after the windows an earlier run consumed, whatever the corpus's
    length has become. `__len__` stays the full epoch, so Lightning's epoch bookkeeping (the batch counters it restores from
    a checkpoint count from the epoch's start) lines up."""

    def __init__(self, n: int, seed: int, seen: np.ndarray | None = None):
        self.n, self.seed, self.seen, self.epoch = n, seed, np.empty(0, dtype=np.int64) if seen is None else seen, 0

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        order = stage_order(self.n, self.seed + self.epoch, self.seen if self.epoch == 0 else np.empty(0, dtype=np.int64))
        self.epoch += 1
        return iter(order.tolist())


class GPTData(L.LightningDataModule):
    def __init__(self, cfg: Config, root: Path | None = None, seen: np.ndarray | None = None):
        super().__init__()
        self.cfg = cfg
        self.seen = seen  # windows an earlier run consumed (a resumed run skips them)
        self.root = root if root is not None else corpus_dir(cfg.dataset)

    def prepare_data(self) -> None:
        load_meta(self.cfg.dataset, "train", root=self.root)  # fails with the command to run if `prepare` has not been
        load_meta(self.cfg.dataset, "validation", root=self.root)

    def setup(self, stage: str | None = None) -> None:
        root, bs = self.root, self.cfg.block_size
        self.train_ds = Windows(root / "train", bs)
        val = Windows(root / "validation", bs)
        self.val_ds = Subset(val, val_window_ids(len(val), bs, self.cfg.val_tokens))

    def train_dataloader(self) -> DataLoader:
        n = self.cfg.num_workers
        return DataLoader(self.train_ds, batch_size=self.cfg.batch_size, sampler=PermSampler(len(self.train_ds), self.cfg.seed, self.seen), drop_last=True, num_workers=n, persistent_workers=n > 0, pin_memory=torch.cuda.is_available())

    def val_dataloader(self) -> DataLoader:
        n = min(2, self.cfg.num_workers)
        return DataLoader(self.val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=n, persistent_workers=n > 0, pin_memory=torch.cuda.is_available())
