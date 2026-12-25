"""Interp settings: the project's fields on top of the shared `RunConfig`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from zoo.training import RunConfig


@dataclass(kw_only=True)
class Config(RunConfig):
    ckpt: str  # a gpt run's checkpoint, e.g. runs/gpt/<run id>/checkpoints/last.ckpt (its EMA weights are used)
    use_ema: bool = True  # load the checkpoint's EMA weights rather than the live ones
    n_latents: int = 4096  # CLT features per layer
    k: int = 32  # active features per token per layer (TopK)
    k_aux: int = 256  # AuxK: dead features of a layer reconstruct that layer's residual with their top k_aux
    dead_tokens: int = 2_000_000  # a feature that has not fired for this many tokens counts as dead
    lm_bf16: bool = True  # run the frozen GPT under bf16 autocast on CUDA (it was trained in bf16); the CLT keeps the trainer's precision
    batch_size: int = 32  # windows per step (block_size tokens each; tokens per step = batch_size * block_size)
    block_size: int = 256  # window length (at most the model's)
    lr: float = 2e-4  # peak
    lr_schedule: Literal["constant", "cosine", "linear", "onecycle"] = "linear"  # linear decay to min_lr_ratio x peak
    warmup: int = 200
    max_steps: int = 3000
    precision: str = "32-true"  # the CLT is small and FVU needs the precision; the GPT's own matmuls follow it
    compile: bool = False  # TopK + dense decode: not worth compiling
    num_workers: int = 2
    val_every: int = 500  # optimizer steps between validations, plus one at the last step
    val_windows: int = 64  # fixed validation windows
    log_every: int = 25
    group: str | None = "clt"
