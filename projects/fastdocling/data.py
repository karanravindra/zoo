"""fastdocling data: the target's own greedy page markup (DocLang or DocTags) over page images (written by `prepare`), collated for the frozen target."""

from __future__ import annotations

import io
import warnings

import lightning as L
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor

from config import TrainConfig
from pages import distill_shards, page_prompt


def chat_prompt(processor, prompt: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


class Pages(Dataset):
    """(image bytes, response tokens, fine). `fine` is the image route `prepare` ran the page on (the v2 density router's pick:
    256 image tokens per tile instead of 64); builds of the 258M have no such column, and every page is False."""

    def __init__(self, ds):
        self.ds = ds
        self.fine = np.array(ds["fine"], dtype=bool) if "fine" in ds.column_names else np.zeros(len(ds), dtype=bool)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        r = self.ds[i]
        return r["image"], r["tokens"], bool(self.fine[i])


class RouteBatches:
    """Batches of page indices that share one image route: the target takes the route per batch (`tile_fine_mask`), and the two
    routes have different image token counts. Shuffles within each route and then the batches; a short last batch of a route is
    dropped when `drop_last`."""

    def __init__(self, fine: np.ndarray, batch_size: int, shuffle: bool, drop_last: bool, seed: int = 0):
        self.fine, self.batch_size, self.shuffle, self.drop_last, self.seed, self.epoch = fine, batch_size, shuffle, drop_last, seed, 0

    def _batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        out = []
        for route in (False, True):
            idx = np.flatnonzero(self.fine == route)
            if self.shuffle:
                rng.shuffle(idx)
            for i in range(0, len(idx), self.batch_size):
                if len(idx[i : i + self.batch_size]) == self.batch_size or not self.drop_last:
                    out.append(idx[i : i + self.batch_size].tolist())
        if self.shuffle:
            rng.shuffle(out)
        return out

    def __iter__(self):
        batches = self._batches()
        self.epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        return sum(-(-n // self.batch_size) if not self.drop_last else n // self.batch_size
                   for n in (int((self.fine == r).sum()) for r in (False, True)))


class DistillData(L.LightningDataModule):
    """Pages split by index: the first `val_pages` are validation. The collate builds image+prompt with the target's processor
    and appends the stored response tokens, so what the drafter sees is exactly what the target generated."""

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None) -> None:
        files = distill_shards(self.cfg.data, target=self.cfg.target, prompt=self.cfg.prompt)
        ds = load_dataset("parquet", data_files=files, split="train")
        n = self.cfg.val_pages
        self.val_ds, self.train_ds = Pages(ds.select(range(n))), Pages(ds.select(range(n, len(ds))))
        self.processor = AutoProcessor.from_pretrained(self.cfg.target)
        self.prompt = chat_prompt(self.processor, page_prompt(self.cfg.target, self.cfg.prompt))

    def collate(self, rows):
        routes = {fine for _, _, fine in rows}
        if len(routes) > 1:
            raise ValueError("a batch takes one image route; build batches with RouteBatches")
        route = {"fine_route": True} if routes == {True} else {}  # the v1 processor has no such argument
        images = [[Image.open(io.BytesIO(b)).convert("RGB")] for b, _, _ in rows]
        enc = self.processor(text=[self.prompt] * len(rows), images=images, padding=True, return_tensors="pt", **route)
        seqs, masks, kept = [], [], []
        for i, (_, toks, _) in enumerate(rows):
            prompt_ids = enc["input_ids"][i, enc["attention_mask"][i].bool()]
            prompt_len = len(prompt_ids)
            if prompt_len >= self.cfg.max_len - 1:
                warnings.warn(f"a page's prompt alone is {prompt_len} tokens (image route "
                              f"{'fine' if route else 'coarse'}), over max_len={self.cfg.max_len}: dropped; raise --max-len")
            resp = torch.tensor(toks[: max(self.cfg.max_len - prompt_len, 0)], dtype=torch.long)
            if len(resp) < 2:  # one target-provided token followed by at least one draft target
                continue
            kept.append(i)
            seqs.append(torch.cat([prompt_ids, resp]))
            masks.append(torch.cat([torch.zeros(prompt_len, dtype=torch.bool), torch.ones(len(resp), dtype=torch.bool)]))
        if not kept:
            return None
        T = max(len(s) for s in seqs)
        pad = self.processor.tokenizer.pad_token_id
        ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        resp_mask = torch.zeros(len(seqs), T, dtype=torch.bool)
        attn = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            ids[i, : len(s)], resp_mask[i, : len(s)], attn[i, : len(s)] = s, m, 1
        pixel_mask, fine_mask = enc.get("pixel_attention_mask"), enc.get("tile_fine_mask")
        return dict(input_ids=ids, attention_mask=attn, mask=resp_mask, pixel_values=enc["pixel_values"][kept],
                    pixel_attention_mask=pixel_mask[kept] if pixel_mask is not None else None,
                    tile_fine_mask=fine_mask[kept] if fine_mask is not None else None)

    def _loader(self, ds, train: bool) -> DataLoader:
        n = self.cfg.num_workers
        batches = RouteBatches(ds.fine, self.cfg.batch_size, shuffle=train, drop_last=train, seed=self.cfg.seed)
        return DataLoader(ds, batch_sampler=batches, num_workers=n, persistent_workers=n > 0 and train,
                          collate_fn=self.collate, pin_memory=torch.cuda.is_available())

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_ds, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, False)
