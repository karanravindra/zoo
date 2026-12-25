"""Lightning callbacks: EMA of the weights, the validation schedule, steps/s, gradient and weight statistics."""

from __future__ import annotations

import math
from collections.abc import Iterable

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback

from zoo.training.config import val_steps
from zoo.training.stats import ParamStats, Throughput


class EMA(Callback):
    """Exponential moving average of the weights (and a copy of the buffers).

    The average is held as plain tensors rather than a deepcopy of the module, so compiling the model stays
    unaffected. It is swapped in for validation/test, and swapped out again for training. The shadow weights are saved in
    checkpoints under `callbacks["EMA"]`, and `load_into(module)` applies them (for sampling or export).

    It is updated once per optimizer step (not per micro-batch, so gradient accumulation leaves its window alone), and the
    decay warms up: the n-th update uses `min(decay, (1 + n) / (10 + n))`. Without that the average starts at the
    initialization and carries a share `decay ** n` of it (37% after 1/(1 - decay) steps). While the warm-up lasts the window
    is about a ninth of the steps taken so far, which is the same share of training at every run length; a `decay` close
    enough to 1 (0.99999) keeps it so for any run you would make, and 0.999 caps the window at 1000 steps."""

    def __init__(self, decay: float = 0.999, fast: bool = False) -> None:
        self.decay = decay
        self.fast = fast
        self.updates = 0  # optimizer steps averaged so far, which sets the warm-up of the decay
        self.shadow: list[torch.Tensor] | None = None
        self._backup: list[torch.Tensor] | None = None
        self._step = 0  # the trainer's global step at the last batch: it moves only when the optimizer steps
        self._fast_lists = None

    @staticmethod
    def _tensors(module: torch.nn.Module) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        return list(module.parameters()), list(module.buffers())

    @staticmethod
    def _fast_eligible(tensors: list[torch.Tensor]) -> bool:
        return all(t.device.type == "cuda" for t in tensors)

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.shadow is None:  # a resumed run restores it in on_load_checkpoint
            params, buffers = self._tensors(pl_module)
            self.shadow = [t.detach().clone() for t in params + buffers]

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._step = trainer.global_step  # nonzero when resuming
        if self.shadow is not None:  # a resumed run's shadow comes off the checkpoint on the CPU
            params, buffers = self._tensors(pl_module)
            self.shadow = [s.to(t.device) for s, t in zip(self.shadow, params + buffers)]

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if trainer.global_step == self._step:  # a micro-batch inside a gradient accumulation window: the weights are the same
            return
        self._step = trainer.global_step
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        self.updates += 1
        params, buffers = self._tensors(pl_module)
        n = len(params)
        if self.fast and params and self._fast_eligible(params + buffers + self.shadow):
            # Keep the same foreach kernels and tensor order as the ordinary path. Rebuild if a
            # module or checkpoint replaced any tensor; these references are never checkpointed.
            live = params + buffers
            cache = self._fast_lists
            if (
                cache is None
                or cache[0] != n
                or len(cache[1]) != len(live)
                or any(a is not b for a, b in zip(cache[1], live))
                or len(cache[2]) != len(self.shadow)
                or any(a is not b for a, b in zip(cache[2], self.shadow))
            ):
                cache = (n, live, list(self.shadow), self.shadow[:n], self.shadow[n:], params, buffers)
                self._fast_lists = cache
            torch._foreach_lerp_(cache[3], cache[5], 1 - decay)
            if buffers:
                torch._foreach_copy_(cache[4], cache[6])
        else:
            torch._foreach_lerp_(self.shadow[:n], [p.detach() for p in params], 1 - decay)
            if buffers:
                torch._foreach_copy_(self.shadow[n:], [b.detach() for b in buffers])

    def _swap_in(self, pl_module: L.LightningModule) -> None:
        params, buffers = self._tensors(pl_module)
        live = params + buffers
        self._backup = [t.detach().clone() for t in live]
        with torch.no_grad():
            torch._foreach_copy_(live, self.shadow)

    def _swap_out(self, pl_module: L.LightningModule) -> None:
        params, buffers = self._tensors(pl_module)
        with torch.no_grad():
            torch._foreach_copy_(params + buffers, self._backup)
        self._backup = None

    def on_validation_start(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking and self.shadow is not None:
            self._swap_in(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        if self._backup is not None:
            self._swap_out(pl_module)

    def on_test_start(self, trainer, pl_module) -> None:
        if self.shadow is not None:
            self._swap_in(pl_module)

    def on_test_end(self, trainer, pl_module) -> None:
        if self._backup is not None:
            self._swap_out(pl_module)

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "updates": self.updates}

    def load_state_dict(self, state_dict: dict) -> None:
        self.shadow = state_dict["shadow"]
        self._fast_lists = None
        self.updates = state_dict.get("updates", 1 << 30)  # a checkpoint from before the warm-up has long since passed it

    @classmethod
    def load_from_checkpoint(cls, path) -> EMA:
        """The averaged weights saved in a Lightning checkpoint, ready for `load_into`."""
        ema = cls()
        ema.shadow = torch.load(path, map_location="cpu", weights_only=True)["callbacks"]["EMA"]["shadow"]
        return ema

    def load_into(self, module: torch.nn.Module) -> None:
        """Copy the averaged weights into `module` (same architecture as the trained one)."""
        params, buffers = self._tensors(module)
        with torch.no_grad():
            torch._foreach_copy_(params + buffers, [t.to(params[0].device) for t in self.shadow])


class ValSchedule(Callback):
    """Validates after the given optimizer steps and no others: `steps`, or with `every` the `val_steps(every, total, growth)` of the run,
    whose length Lightning knows at the start of the fit. `make_trainer` adds one for `cfg.val_every` and builds the trainer to ask after
    every batch (`val_check_interval=1`, counted across epochs); Lightning skips a validation while `limit_val_batches` is 0, so this sets
    that after each batch, open only on the batch whose optimizer step lands on the schedule (not the other micro-batches of an accumulated
    step: a fixed interval in micro-batches drifts off the steps once an epoch's batches are not a multiple of the accumulation). The step
    counter is the trainer's, so a resumed run keeps its schedule."""

    def __init__(self, steps: Iterable[int] = (), every: int = 0, growth: float = 0.0):
        self.steps = frozenset(steps)
        self.every, self.growth = every, growth
        self.limit: int | float = 1.0
        self._step = 0  # the trainer's global step at the last batch: it moves only when the optimizer steps

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.every:
            total = trainer.estimated_stepping_batches
            if math.isinf(total):
                raise ValueError("--val-every needs a run of known length: set --epochs or --max-steps")
            self.steps = frozenset(val_steps(self.every, int(total), self.growth))

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.limit = trainer.limit_val_batches  # what the run asked for, put back at the end
        self._step = trainer.global_step  # nonzero when resuming

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx: int) -> None:
        stepped, self._step = trainer.global_step != self._step, trainer.global_step
        trainer.limit_val_batches = self.limit if stepped and trainer.global_step in self.steps else 0

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        trainer.limit_val_batches = self.limit


class ThroughputMonitor(Callback):
    """Logs `steps_per_s` every `every` steps, leaving validation time out of the reading."""

    def __init__(self, every: int = 50) -> None:
        self.every = every
        self.tp = Throughput()

    def on_train_start(self, trainer, pl_module) -> None:
        self._step = trainer.global_step
        self.tp.restart(self._step)

    def on_validation_start(self, trainer, pl_module) -> None:
        self.tp.pause()

    def on_validation_end(self, trainer, pl_module) -> None:
        self.tp.resume()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = trainer.global_step
        if step == self._step:
            return
        self._step = step
        if step % self.every == 0:
            # Lightning has synced the device by the time it logs, and `self.log` below forces it for this step.
            pl_module.log("perf/steps_per_s", self.tp.tick(step), on_step=True, on_epoch=False)


class ParamStatsMonitor(Callback):
    """Logs `zoo.training.stats.ParamStats` (gradient norm, weight norm, update ratio, gradient direction) under `stats/`.

    Gradient norms are measured before Lightning's clipping, which runs after `on_before_optimizer_step`."""

    def __init__(self, every: int = 50, detail_every: int = 100) -> None:
        self.every, self.detail_every = every, detail_every
        self.stats: ParamStats | None = None
        self._step = 0

    def on_train_start(self, trainer, pl_module) -> None:
        self.stats = ParamStats(pl_module, every=self.detail_every)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        self._step = trainer.global_step + 1  # global_step counts finished optimizer steps
        self.stats.grads(self._step)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self.stats.stepped(self._step)
        if self._step % self.every == 0:
            overall, _ = self.stats.read()
            pl_module.log_dict({f"stats/{k}": v for k, v in overall.items()}, on_step=True, on_epoch=False)
