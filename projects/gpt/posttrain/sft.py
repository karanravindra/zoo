"""Supervised fine-tuning of the GPT checkpoint, with loss only on assistant tokens."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
from config import Config, ReaderSFTConfig, SFTConfig
from cut_cross_entropy import linear_cross_entropy
from data import IM_END, load_tokenizer
from loading import load_scoring_model
from model import Llama
from posttrain.sft_data import IGNORE, SFT_DATA, special_id
from torch.utils.data import DataLoader, Dataset

from zoo.training import ValSchedule, compile_, make_scheduler, make_trainer
from zoo.utils.device import seed_everything


class AssistantTurns(Dataset):
    def __init__(self, examples: list, width: int, pad_id: int):
        self.examples, self.width, self.pad_id = examples, width, pad_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids, labels = self.examples[index]
        padding = self.width - len(ids) + 1
        return torch.tensor(ids[:-1] + [self.pad_id] * padding), torch.tensor(labels[1:] + [IGNORE] * padding)


class LitSFT(L.LightningModule):
    def __init__(self, cfg: dict, sft: dict, net: Llama | None = None):
        super().__init__()
        self.save_hyperparameters(ignore=["net"])
        self.cfg = Config.from_dict(cfg)
        self.sft = SFTConfig.from_dict(sft)
        self.reader = sft.get("reader", False)
        self.end_id = sft.get("end_id")
        if self.reader and self.end_id is None:
            raise ValueError("reader SFT requires the tokenizer's assistant end token id")
        self.net = net if net is not None else Llama(self.cfg)

    def setup(self, stage: str) -> None:
        if stage == "fit" and self.sft.compile:
            compile_(self.net, cudagraphs=False)

    def loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, labels = batch
        h, weight = self.net(x), self.net.classifier_weight
        if self.reader:
            return self.reader_losses(h, weight, labels)[0]
        if self.device.type == "cuda" and "bf16" in self.sft.precision:
            return linear_cross_entropy(h.bfloat16(), weight.bfloat16(), labels, ignore_index=IGNORE)
        return F.cross_entropy(F.linear(h, weight).float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE)

    def reader_losses(self, h, weight, labels):
        mask = labels.ne(IGNORE)
        # Only project supervised positions, not the much longer context.
        selected = F.cross_entropy(F.linear(h[mask], weight).float(), labels[mask], reduction="none")
        rows = torch.arange(labels.shape[0], device=labels.device)[:, None].expand_as(labels)[mask]
        sums = selected.new_zeros(labels.shape[0]).scatter_add(0, rows, selected)
        counts = mask.sum(dim=1)
        loss = (sums / counts.clamp_min(1)).mean()
        end = labels[mask].eq(self.end_id)
        return loss, selected, end

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        loss = self.loss(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=False, batch_size=len(batch[0]))
        return loss

    def validation_step(self, batch, batch_idx) -> None:
        if not self.reader:
            self.log("val/loss", self.loss(batch), on_step=False, on_epoch=True, batch_size=int(batch[1].ne(IGNORE).sum()))
            return
        x, labels = batch
        loss, selected, end = self.reader_losses(self.net(x), self.net.classifier_weight, labels)
        self.log("val/loss", loss, on_step=False, on_epoch=True, batch_size=len(x))
        for name, mask in (("content", ~end), ("end", end)):
            n = int(mask.sum())
            if n:
                self.log(f"val/loss_{name}", selected[mask].mean(), on_step=False, on_epoch=True, batch_size=n)

    def on_before_optimizer_step(self, optimizer) -> None:
        if self.reader and self.sft.grad_clip:
            norms = [p.grad.detach().float().norm() for p in self.net.parameters() if p.grad is not None]
            if norms:
                norm = torch.stack(norms).norm()
                self.log("train/grad_clip_fraction", (norm > self.sft.grad_clip).float(), on_step=True, on_epoch=True, batch_size=1)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.sft.lr, betas=(0.9, 0.95))
        scheduler = make_scheduler(optimizer, self.sft, self.trainer.estimated_stepping_batches)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def reader_steps(total: int) -> set[int]:
    return {max(1, round(total * fraction)) for fraction in (0.1, 0.25, 0.5, 0.75, 1.0)}


class ReaderValidation(ValSchedule):
    def __init__(self):
        super().__init__([])

    def on_fit_start(self, trainer, pl_module):
        self.steps = frozenset(reader_steps(int(trainer.estimated_stepping_batches)))


class ReaderSnapshots(L.Callback):
    """Save live optimizer-step snapshots at the reader schedule's fractions."""

    def on_fit_start(self, trainer, pl_module):
        total = int(trainer.estimated_stepping_batches)
        self.steps = reader_steps(total)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step in self.steps:
            self.steps.remove(step)
            directory = Path(trainer.default_root_dir) / "checkpoints"
            directory.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(str(directory / f"reader-step={step}.ckpt"))


def is_reader_data(cfg: SFTConfig, data: dict) -> bool:
    reader = data.get("mix") in ("reader-v1", "reader-v2")
    if isinstance(cfg, ReaderSFTConfig) and not reader:
        raise ValueError("reader-sft requires a dataset with mix=reader-v1 or reader-v2")
    return reader


def train_sft(cfg: SFTConfig) -> None:
    seed_everything(cfg.seed, cfg.deterministic)
    path = Path(cfg.data) if cfg.data else SFT_DATA
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        data = json.load(stream)
    reader = is_reader_data(cfg, data)
    if reader and cfg.ema:
        raise ValueError("reader SFT snapshots require --ema 0 (live weights)")
    if reader and cfg.val_every:
        raise ValueError("reader SFT validates at fixed fractions of the run (reader_steps), so --val-every does not apply")
    base = load_scoring_model(Path(cfg.base_ckpt), "cpu")
    if (data["tokenizer"], data["vocab_size"]) != (base.cfg.tokenizer, base.cfg.vocab_size):
        raise ValueError("SFT data and checkpoint must use the same tokenizer and vocabulary")
    width = data["max_length"]
    if not 1 <= width <= base.cfg.block_size:
        raise ValueError(f"SFT max length must be in [1, {base.cfg.block_size}] for this checkpoint")
    # Each row is one conversation and padding is entirely to the right.
    base.cfg.doc_mask = False
    base.cfg.fp8 = "off"
    sft = asdict(cfg)
    if reader:
        sft.update(reader=True, end_id=special_id(load_tokenizer(base.cfg), IM_END), data_sha256=digest)
    module = LitSFT(asdict(base.cfg), sft, net=base.net.train())
    kwargs = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())
    train = DataLoader(AssistantTurns(data["train"], width, base.cfg.eot_id), shuffle=True,
                       generator=torch.Generator().manual_seed(cfg.seed), **kwargs)
    val = DataLoader(AssistantTurns(data["val"], width, base.cfg.eot_id), **kwargs)
    callbacks = ([ReaderValidation()] + ([] if cfg.dev else [ReaderSnapshots()])) if reader else []
    trainer = make_trainer(cfg, "gpt", stage="sft", monitor="val/loss", devices=1, callbacks=callbacks)
    for logger in trainer.loggers:
        logger.log_hyperparams({"data_sha256": digest, "train_examples": len(train.dataset), "val_examples": len(val.dataset)})
    trainer.fit(module, train, val)
