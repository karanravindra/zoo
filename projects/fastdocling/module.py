"""LitDrafter: a drafter trained against the frozen target's hidden states.

The target is deliberately *not* a registered submodule (it sits in a one-element list): the EMA callback, the param-stat
callback and checkpoints all walk `module.parameters()`, and none of them should touch 500 MB of frozen weights. So a checkpoint
holds only the drafter, and the target is rebuilt from `cfg.target`.
"""

from __future__ import annotations

import lightning as L
import torch
from transformers import AutoConfig, AutoModelForImageTextToText

from config import TrainConfig
from drafters.base import Features, make_drafter

from zoo.training import compile_, make_scheduler


def load_target(name: str, device, dtype=torch.bfloat16) -> torch.nn.Module:
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)
    return model.requires_grad_(False).eval().to(device)


class ScaledEmbedding(torch.nn.Module):
    """The target's tied token embedding as the drafters use it. Granite scales the input embeddings by `embedding_multiplier`
    (12 for the v2 models) and divides the logits by `logits_scaling` (4); the Llama-based 258M has neither (both 1).
    Lookups carry the first and `weight` carries the second (`h @ weight.T` is the target's logits, and its argmax too), so a
    drafter never needs to know. Dividing by a power of two is exact in bf16."""

    def __init__(self, embedding: torch.nn.Embedding, in_scale: float = 1.0, logit_scale: float = 1.0):
        super().__init__()
        self.embedding, self.in_scale = embedding, in_scale
        self.weight = embedding.weight if logit_scale == 1 else embedding.weight.detach() / logit_scale

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.embedding(ids)
        return out if self.in_scale == 1 else out * self.in_scale


def target_embed(target: torch.nn.Module) -> ScaledEmbedding:
    text = target.config.text_config
    return ScaledEmbedding(target.get_input_embeddings(), getattr(text, "embedding_multiplier", 1.0), getattr(text, "logits_scaling", 1.0))


class LitDrafter(L.LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = TrainConfig.from_dict(cfg)
        text = AutoConfig.from_pretrained(self.cfg.target).text_config
        self.hidden_size = text.hidden_size
        self.drafter = make_drafter(self.cfg, text.hidden_size, len(self.cfg.feature_layers))
        self._target: list[torch.nn.Module] = []  # lazily loaded, see the module docstring
        self._embed: list[ScaledEmbedding] = []

    @property
    def target(self) -> torch.nn.Module:
        if not self._target:
            self._target.append(load_target(self.cfg.target, self.device))
            self._embed.clear()
        if next(self._target[0].parameters()).device != self.device:
            self._target[0].to(self.device)
            self._embed.clear()  # the scaled copy of the weight must follow the target
        return self._target[0]

    @property
    def embed(self) -> ScaledEmbedding:
        target = self.target
        if not self._embed:
            self._embed.append(target_embed(target))
        return self._embed[0]

    def setup(self, stage: str) -> None:
        if self.cfg.compile and stage == "fit":
            compile_(self.drafter)

    @torch.no_grad()
    def features(self, batch: dict) -> Features:
        target = self.target
        route = {} if batch.get("tile_fine_mask") is None else {"tile_fine_mask": batch["tile_fine_mask"]}  # v2: the batch's image route
        out = target.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           pixel_values=batch["pixel_values"].to(torch.bfloat16),
                           pixel_attention_mask=batch["pixel_attention_mask"], output_hidden_states=True, **route)
        hs = out.hidden_states
        hidden = torch.cat([hs[i] for i in self.cfg.feature_layers], dim=-1)
        return Features(hidden=hidden, last=out.last_hidden_state, input_ids=batch["input_ids"], mask=batch["mask"],
                        embed=self.embed)

    def _step(self, batch, prefix: str, on_step: bool):
        if batch is not None:
            out = self.drafter(self.features(batch))
            n = int(out.valid.any(-1).sum())
            if n:
                return self._log_drafts(out, prefix, on_step, n)
        if not on_step:
            return None
        if self.trainer.world_size == 1:
            return None
        # A rank with no usable targets still participates in distributed gradient reduction.
        return torch.stack([p.reshape(-1)[0] for p in self.drafter.parameters() if p.requires_grad]).sum() * 0

    def _log_drafts(self, out, prefix: str, on_step: bool, n: int):
        chain = out.match.long().cumprod(dim=1)
        self.log(f"{prefix}/loss", out.loss, on_step=on_step, on_epoch=True, batch_size=n)
        # Expected extra tokens accepted per verification pass under greedy verification (the bonus token comes on top).
        self.log(f"{prefix}/accept_len", chain.sum(1).float().mean(), on_step=on_step, on_epoch=True, batch_size=n)
        for name, value in (out.logs or {}).items():
            self.log(f"{prefix}/{name}", value, on_step=on_step, on_epoch=True, batch_size=n)
        for j in range(out.match.shape[1]):
            denom = out.valid[:, j].sum().clamp(min=1)
            self.log(f"{prefix}/acc@{j + 1}", out.match[:, j].sum() / denom, on_epoch=True, batch_size=n)
        return out.loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train", True)

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val", False)

    def test_step(self, batch, batch_idx):
        self._step(batch, "test", False)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.drafter.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        return {"optimizer": opt, "lr_scheduler": make_scheduler(opt, self.cfg, int(self.trainer.estimated_stepping_batches))}
