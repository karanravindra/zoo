"""`cli.py profile`'s flags, apart from `profile_training.py` so that `cli.py` does not import Lightning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from config import Config


@dataclass
class ProfileConfig:
    """Offline CUDA training-step profiling: synthetic batches, no dataset or W&B.

    --warmup-steps is untimed execution warmup; --model.warmup is LR warmup
    and defaults to zero for the L12 reference.
    """

    run: bool = False  # required: this executes training steps on randomly initialized weights
    show_model_config: bool = False  # print model settings and exit without executing steps or requiring CUDA
    model: Config = field(default_factory=lambda: Config(
        aspect=64, n_layers=12, ff_mult=4, vocab_size=16384, block_size=2048,
        global_batch=16384, batch_size=8, doc_mask=True, fp8="tensorwise",
        warmup=0, lr=0.0013, lr_width_exp=1.0,
    ))  # project training settings; use --model.* flags
    warmup_steps: int = 10  # includes compilation and optimizer-state initialization
    windows: int = 5  # independent synchronized timing windows
    steps_per_window: int = 10  # optimizer steps per window
    batch_pool: int = 8  # fixed preallocated synthetic micro-batches, cycled during measurement
    mean_doc_tokens: int = 512  # geometric document length; synthetic, not a corpus distribution
    fast_norm: bool = False  # install experimental training norms before compilation
    fused_adamw: bool = False  # synthetic only: use fused AdamW after manual gradient clipping
    trace_steps: int = 0  # > 0: capture this many extra steps after timing
    trace_path: Path | None = None  # required with trace_steps; must not already exist
