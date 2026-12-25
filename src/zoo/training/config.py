"""The runtime settings every training script shares."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal


@dataclass
class RunConfig:
    """Base for a project's `Config`: `class Config(RunConfig): ...` adds the project's own fields.

    Keep subclasses plain, serializable dataclasses; the whole config is logged to W&B and saved in checkpoints."""

    epochs: int = 10  # passes over the training set
    max_steps: int = -1  # stop after this many optimizer steps (-1 = use epochs)
    seed: int = 0  # Python, NumPy and torch RNGs
    deterministic: bool = False  # deterministic kernels (slower)
    benchmark: bool = False  # cuDNN autotuner: faster convolutions when the input shapes are fixed; off whenever --deterministic is on
    precision: str = "bf16-mixed"  # Lightning precision: "bf16-mixed", "32-true", "16-mixed", ...
    matmul_precision: Literal["highest", "high", "medium"] = "high"  # float32 matmuls: "high" runs them on TF32 tensor cores (NVIDIA), "highest" is exact fp32; bf16 matmuls and MPS are unaffected
    grad_clip: float = 0.0  # max gradient norm (0 = off)
    lr_schedule: Literal["constant", "cosine", "linear", "onecycle"] = "cosine"  # "constant" = no decay; see zoo.training.make_scheduler
    warmup: int = 0  # linear warmup steps (constant, cosine, linear)
    min_lr_ratio: float = 0.0  # final lr as a fraction of the peak (cosine, linear)
    ema: float = 0.0  # decay of the weight average (0 = off), e.g. 0.999; validation and test use the average
    compile: bool = True  # compile the model (see zoo.training.compile_); --no-compile for quick CPU checks
    num_workers: int = 4  # DataLoader workers
    log_every: int = 50  # steps between logged train metrics
    val_every: int = 0  # optimizer steps between validations (and what runs with them: image grids, samples, the best checkpoint), plus one at the last step; 0 = once per epoch
    val_growth: float = 0.0  # with val_every: validate again once the step count has grown by this fraction (but at least val_every steps later), so a long run validates less often as it goes; 0 = every val_every steps
    wandb: Literal["online", "offline", "disabled"] = "online"  # W&B mode; offline runs upload later with `wandb sync`
    name: str | None = None  # W&B run name
    group: str | None = None  # W&B group, e.g. the stage of a multi-stage project or a sweep's name
    tags: tuple[str, ...] = ()  # W&B tags
    csv: bool = True  # also write metrics.csv locally, a backup if W&B is unreachable
    dev: bool = False  # throwaway run: no W&B, no checkpoints, outputs in a temp dir deleted on exit

    def __post_init__(self) -> None:
        if self.val_every < 0 or self.val_growth < 0:
            raise ValueError(f"val_every and val_growth cannot be negative (got {self.val_every}, {self.val_growth})")

    @classmethod
    def from_dict(cls, d: dict):
        """Rebuild from a saved config, ignoring keys the class no longer has (so old checkpoints keep loading)."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def val_steps(every: int, total: int, growth: float = 0.0) -> list[int]:
    """The optimizer steps a run of `total` steps validates after (`RunConfig.val_every`, `val_growth`): `every` apart at first, then each
    a `growth` fraction after the one before, and always the last. A point depends only on the ones before it, so it is the same in a run
    of any length, and none falls within `every` steps of the last."""
    if every < 1 or growth < 0:
        raise ValueError(f"every must be at least 1 and growth at least 0 (got {every}, {growth})")
    steps, s = [], 0
    while (s := s + max(every, round(s * growth))) < total:
        steps.append(s)
    while steps and total - steps[-1] < every:
        steps.pop()
    return steps + [total]
