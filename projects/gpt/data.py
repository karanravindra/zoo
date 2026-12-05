"""GPT data: token-shard corpora from `prepare` (one per source), served as fixed-length windows, with a mix of sources drawn by weight."""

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


def raw_root(source: str) -> Path:
    return DATA_ROOT / "gpt" / "raw" / source


def raw_dir(source: str) -> Path:
    return current_build(raw_root(source))


def tokenizer_dir(name: str) -> Path:
    return DATA_ROOT / "gpt" / "tokenizers" / name


def tokens_dir(tokenizer: str, vocab_size: int, source: str) -> Path:
    """The encoded corpus of one source: tokenizer.json (a copy of the set's), train/ and validation/."""
    return DATA_ROOT / "gpt" / "tokens" / f"{tokenizer}-{vocab_size}" / source


def corpus_root(cfg: Config, source: str | None = None) -> Path:
    """The encoded corpus of `source` (the first source of the mix by default) at the config's tokenizer and vocabulary."""
    return tokens_dir(cfg.tokenizer, cfg.vocab_size, source or next(iter(cfg.mix_weights)))


def load_meta(root: Path, split: str) -> dict:
    path = root / split / "meta.json"
    if not path.exists():
        source = root.name
        raise SystemExit(f"{path} does not exist: run `uv run projects/gpt/cli.py download --source {source}`, `tokenizer` and `encode` first")
    return json.loads(path.read_text())


def load_tokenizer(cfg: Config) -> gt.Tokenizer:
    """The config's tokenizer: the set's own file, or the copy in the corpus when the set is not on this machine."""
    path = tokenizer_dir(cfg.tokenizer) / f"tokenizer-{cfg.vocab_size}.json"
    if not path.is_file():
        path = corpus_root(cfg) / "tokenizer.json"
        print(f"warning: {tokenizer_dir(cfg.tokenizer)} has no tokenizer-{cfg.vocab_size}.json: using {path}", file=sys.stderr)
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


def mix_plan(lengths: list[int], weights: list[float], seed: int) -> np.ndarray:
    """The windows of one epoch over a mix, as indices into the sources' windows laid end to end. Source `i` gets the share
    `weights[i]` (they sum to 1) of the epoch, drawn as a seeded random subset of its windows, so no window repeats within an
    epoch: the epoch is as long as the most limiting source allows, `min(length / weight)` windows. The plan is a pure function
    of its arguments, so a resumed run rebuilds the same one."""
    n = int(min(length / w for length, w in zip(lengths, weights)))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    parts = [offsets[i] + np.random.default_rng([seed, i]).permutation(length)[: int(n * w)] for i, (length, w) in enumerate(zip(lengths, weights))]
    return np.concatenate(parts).astype(np.int64)


class MixWindows(Dataset):
    """The training windows of several encoded sources as one dataset: item `i` is window `plan[i]` of the sources laid end to end
    (`mix_plan`). Shuffling is the sampler's job, so a batch is a random draw of the plan, about the mix's shares of each source."""

    def __init__(self, roots: dict[str, Path], weights: dict[str, float], block_size: int, seed: int) -> None:
        self.names = list(roots)
        self.parts = [Windows(root / "train", block_size) for root in roots.values()]
        lengths = [len(p) for p in self.parts]
        self.offsets = np.concatenate([[0], np.cumsum(lengths)])
        self.plan = mix_plan(lengths, [weights[n] for n in self.names], seed)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, i: int) -> torch.Tensor:
        g = int(self.plan[i])
        k = int(np.searchsorted(self.offsets, g, side="right")) - 1
        return self.parts[k][g - int(self.offsets[k])]

    def shares(self) -> dict[str, float]:
        """The fraction of the plan from each source (the mix's weights, up to rounding)."""
        k = np.searchsorted(self.offsets, self.plan, side="right") - 1
        return {n: float((k == i).mean()) for i, n in enumerate(self.names)}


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
        return DataLoader(self.train_ds, batch_size=self.cfg.batch_size, sampler=PermSampler(len(self.train_ds), self.cfg.seed, self.seen), drop_last=True, num_workers=n, persistent_workers=n > 0, pin_memory=True)

    def val_dataloader(self) -> list[DataLoader]:
        n = min(2, self.cfg.num_workers)
        return [DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=n, persistent_workers=n > 0, pin_memory=True) for ds in self.val_ds]
