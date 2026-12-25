"""Lightning glue shared by every project: `RunConfig`, `make_trainer` (W&B + CSV + checkpoints), callbacks.

The names load on first use, so a script that only wants `RunConfig` (a project's config module, an evaluation) does not import Lightning,
which costs seconds."""

import importlib

_EXPORTS = {
    "EMA": "callbacks", "ParamStatsMonitor": "callbacks", "ThroughputMonitor": "callbacks", "ValSchedule": "callbacks",
    "RunConfig": "config", "val_steps": "config",
    "BatchedMuon": "optim", "JointOptimizer": "optim", "muon_class": "optim",
    "load_module": "media", "log_images": "media",
    "make_scheduler": "schedule",
    "channels_last_": "trainer", "compile_": "trainer", "make_trainer": "trainer",
}  # fmt: skip

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
