"""Build the Lightning `Trainer` (W&B + CSV logging, checkpointing) from a `RunConfig`."""

from __future__ import annotations

import atexit
import json
import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from zoo.paths import runs_root
from zoo.training.callbacks import (
    EMA,
    ParamStatsMonitor,
    ThroughputMonitor,
    ValSchedule,
)
from zoo.training.config import RunConfig


def compile_(model: torch.nn.Module, cudagraphs: bool = True) -> torch.nn.Module:
    """Compile in place (not `torch.compile(model)`, which adds `_orig_mod.` to checkpoint keys).

    Call it on the inner network (e.g. `self.net`) in the LightningModule's `setup`, after any weight-dependent copies.
    `dynamic=False`: with dynamic shapes, Python floats become float64 graph inputs, which crash Inductor on MPS and
    slow it down even when they don't; varying shapes just trigger recompiles instead.
    `cudagraphs=False` compiles without CUDA graphs (still compiled, a little slower): needed when gradients are
    accumulated over several micro-batches (`accumulate_grad_batches > 1`), as the next replay overwrites the gradient
    tensors of the previous one before the optimizer has used them (a RuntimeError at the first step)."""
    model.compile(mode="reduce-overhead" if cudagraphs else None, dynamic=False)
    return model


def channels_last_(model: torch.nn.Module, device: torch.device | str) -> torch.nn.Module:
    """In place: the 4D (convolution) weights go to the NHWC memory layout, on CUDA only (where tensor cores want it).

    Call it on the inner network in the LightningModule's `setup`, before `compile_`, with `self.device` (Lightning has it
    set to the target device there, although the weights are still on the CPU). Other devices are left alone: MPS gains
    nothing from it. Only the layout changes, not the values or the state-dict keys, so checkpoints load either way, and
    the input need not be converted (cuDNN picks the layout from the weights)."""
    if torch.device(device).type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


def backfill_history(run, project: str, resume: str) -> None:
    """Replays the logged metrics of the run a checkpoint came from into `run`, up to the checkpoint's step.

    A resumed run is a new W&B run, whose `_step` (the default x-axis) would start again at 0 and which would hold none of
    its parent's history. The parent's rows (`runs/<project>/<parent id>/checkpoints/<ckpt>` names it) are logged again
    with their own `_step`, so the plots run on from the parent's last point. Only the numeric metrics are copied (not
    the text samples or the system stats), and the rows get the time of the replay. A warning is printed and the run
    goes on without history if the parent cannot be read."""
    import wandb

    parent = Path(resume).parent.parent.name
    done = int(torch.load(resume, map_location="cpu", weights_only=False)["global_step"])
    try:
        api = wandb.Api()
        rows = list(api.run(f"{api.default_entity}/{project}/{parent}").scan_history())
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: not copying the history of W&B run {parent} ({e!r}): the new run starts at step 0 without it")
        return
    n = 0
    for row in sorted(rows, key=lambda r: r["_step"]):
        if row.get("trainer/global_step") is None or row["trainer/global_step"] > done:
            continue
        metrics = {k: v for k, v in row.items() if not k.startswith("_") and isinstance(v, (int, float)) and v == v}
        run.log(metrics, step=row["_step"])
        n += 1
    print(f"Copied {n} logged rows of W&B run {parent} (up to step {done:,}) into this run")


def make_trainer(
    cfg: RunConfig,
    project: str,
    *,
    monitor: str | None = None,
    mode: str = "min",
    callbacks: list[Callback] | None = None,
    stage: str | None = None,
    **trainer_kwargs,
) -> L.Trainer:
    """A `Trainer` whose run lives in `runs/<project>/<run id>/` (the W&B run id).

    Layout: `checkpoints/` (best by `monitor` if given, plus `last.ckpt`), `config.json`, `csv/metrics.csv` and
    W&B's own `wandb/` files. The W&B project is `project`, the group is `cfg.group` (or `stage`).
    With `cfg.dev` nothing is logged or kept: no W&B, no checkpoints, outputs in a temp dir deleted on exit.
    `cfg.ema > 0` adds the `EMA` callback. `cfg.val_every > 0` adds a `ValSchedule` (validation after `val_steps` of the run instead of once
    per epoch), unless `callbacks` holds one with its own steps; either way the trainer asks after every batch, so don't pass
    `val_check_interval` or `check_val_every_n_epoch` with it. Extra keyword arguments go to `Trainer` (e.g. `devices`, `strategy`).
    It also sets torch's float32 matmul precision from `cfg.matmul_precision` (process-wide), and cuDNN's autotuner from
    `cfg.benchmark`, which `cfg.deterministic` overrides."""
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    trainer_kwargs.setdefault("benchmark", cfg.benchmark and not cfg.deterministic)
    callbacks = list(callbacks or [])
    if cfg.ema > 0 and not any(isinstance(c, EMA) for c in callbacks):
        callbacks.append(EMA(cfg.ema, fast=getattr(cfg, "fast_ema", False)))
    if cfg.val_every and not any(isinstance(c, ValSchedule) for c in callbacks):
        callbacks.append(ValSchedule(every=cfg.val_every, growth=cfg.val_growth))
    if any(isinstance(c, ValSchedule) for c in callbacks):
        if clash := {"val_check_interval", "check_val_every_n_epoch"} & trainer_kwargs.keys():
            raise ValueError(f"{sorted(clash)} conflict with the validation schedule (--val-every or a ValSchedule callback)")
        trainer_kwargs["val_check_interval"] = 1  # asked after every batch; the ValSchedule opens it on the scheduled optimizer steps
        trainer_kwargs["check_val_every_n_epoch"] = None  # counted across epochs
    callbacks += [ThroughputMonitor(cfg.log_every), ParamStatsMonitor(cfg.log_every)]

    if cfg.dev:
        run_dir = Path(tempfile.mkdtemp(prefix=f"zoo-dev-{project}-"))
        atexit.register(shutil.rmtree, run_dir, ignore_errors=True)
        print(f"Dev run: nothing is logged or kept (scratch outputs in {run_dir}, deleted on exit)")
        loggers, checkpointing = False, False  # no logger, so no LearningRateMonitor either (it refuses to run without one)
    else:
        run_id = uuid.uuid4().hex[:8]  # the same shape as a W&B run id
        run_dir = runs_root(project) / run_id
        run_dir.mkdir(parents=True)
        wandb_logger = WandbLogger(
            project=project,
            id=run_id,
            name=cfg.name,
            group=cfg.group or stage,
            tags=list(cfg.tags),
            save_dir=run_dir,
            mode=cfg.wandb,
            log_model=False,
        )
        wandb_logger.experiment.config.update(asdict(cfg), allow_val_change=True)
        if getattr(cfg, "resume", "") and cfg.wandb == "online":  # a project's resume flag: the run continues the parent's curves
            backfill_history(wandb_logger.experiment, project, cfg.resume)
        loggers = [wandb_logger]
        if cfg.csv:
            loggers.append(CSVLogger(save_dir=run_dir, name="csv", version=""))
        (run_dir / "config.json").write_text(json.dumps({"project": project, "stage": stage, "config": asdict(cfg)}, indent=2))
        checkpointing = True
        callbacks.append(LearningRateMonitor(logging_interval="step"))
        callbacks.append(
            ModelCheckpoint(dirpath=run_dir / "checkpoints", monitor=monitor, mode=mode, save_last=True, save_top_k=1 if monitor else 0)
        )
        print(f"Run {run_id}: {run_dir}")

    return L.Trainer(
        default_root_dir=run_dir,
        max_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        precision=cfg.precision,
        gradient_clip_val=cfg.grad_clip or None,
        log_every_n_steps=cfg.log_every,
        deterministic="warn" if cfg.deterministic else None,  # warn, not error, where no deterministic kernel exists
        logger=loggers,
        enable_checkpointing=checkpointing,
        callbacks=callbacks,
        **trainer_kwargs,
    )
