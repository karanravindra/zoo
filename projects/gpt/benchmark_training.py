"""Serial L12 CUDA sweep. Run from the repository root; no corpus or trainer."""

from __future__ import annotations

import csv
import json
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tyro


@dataclass
class Sweep:
    run: bool = False  # otherwise print the plan only
    output: Path = Path("runs/gpt/profile")  # must be a new directory
    batches: tuple[int, ...] = (8, 12, 16, 20, 32)  # sequences per optimizer step; no accumulation
    ablations: bool = False  # compare individual changes at batch 8 and fused AdamW at 16
    telemetry: bool = False  # sample nvidia-smi on a single-GPU host
    warmup_steps: int = 10
    windows: int = 5
    steps_per_window: int = 6
    budget: int = 2_500_000_000  # project whole optimizer steps that fit this token budget


def plan(c: Sweep):
    if not c.batches or min(*c.batches, c.warmup_steps, c.windows, c.steps_per_window, c.budget) <= 0:
        raise ValueError("supply positive batches, timing settings and token budget")
    if len(set(c.batches)) != len(c.batches):
        raise ValueError("duplicate batch sizes")
    for batch in c.batches:
        yield f"b{batch}", batch, []
    if c.ablations:
        yield "bf16", 8, ["--model.fp8", "off"]
        yield "fast_mask", 8, ["--model.fast-doc-mask"]
        yield "fast_ema", 8, ["--model.fast-ema"]
        yield "fused_adamw", 8, ["--fused-adamw"]
        yield "b16_fused_adamw", 16, ["--fused-adamw"]


def utilization(samples: str, start: float, end: float) -> dict:
    """nvidia-smi uses local time, with milliseconds. Ignore unavailable and truncated samples."""
    all_samples, timed = [], []
    for row in csv.reader(samples.splitlines()):
        try:
            timestamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            value = int(row[1])
        except (IndexError, ValueError):
            continue
        all_samples.append(value)
        if start <= timestamp <= end:
            timed.append(value)
    return {
        "process_gpu_util_pct": statistics.mean(all_samples) if all_samples else None,
        "timed_gpu_util_pct": statistics.mean(timed) if timed else None,
        "timed_samples": len(timed),
    }


def report(label: str, tokens: int, budget: int, log: str, error: str, code: int, samples: str = "") -> dict:
    row = {"case": label, "tokens_per_step": tokens, "budget_steps": budget // tokens}
    if code:
        return dict(row, status="oom" if "cuda out of memory" in error.lower() else "error", exit_code=code)
    # torchao may print diagnostics before the JSON object.
    result = json.loads(log[log.index("{"):])
    timing = result["timing"]
    if timing["tokens_per_step"] != tokens:
        raise ValueError("unexpected accumulation or sequence length")
    if samples:
        row.update(utilization(samples, result["timing_start_unix"], result["timing_end_unix"]))
    return dict(row, status="ok", **{k: timing[k] for k in (
        "timed_optimizer_steps", "timed_tokens", "ms_per_step_median", "tokens_per_second_median"
    )}, peak_allocated_bytes=result["peak_allocated_bytes"], peak_reserved_bytes=result["peak_reserved_bytes"])


def main(c: Sweep):
    cases = list(plan(c))
    if c.run:
        c.output.mkdir(parents=True, exist_ok=False)
    failed = False
    for label, batch, flags in cases:
        tokens = 2048 * batch
        cmd = [sys.executable, str(Path(__file__).with_name("profile_training.py")), "--run",
               "--model.loss", "cce", "--model.batch-size", str(batch), "--model.global-batch", str(tokens),
               "--warmup-steps", str(c.warmup_steps), "--windows", str(c.windows),
               "--steps-per-window", str(c.steps_per_window), *flags]
        print(shlex.join(cmd), flush=True)
        if not c.run:
            continue
        samples = ""
        if c.telemetry:
            path = c.output / f"{label}.csv"
            with path.open("x") as f:
                monitor = subprocess.Popen([
                    "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,power.draw,clocks.sm,memory.used",
                    "--format=csv,nounits", "-lms", "250",
                ], stdout=f)
                try:
                    result = subprocess.run(cmd, text=True, capture_output=True)
                finally:
                    monitor.terminate()
                    monitor.wait()
            samples = path.read_text()
        else:
            result = subprocess.run(cmd, text=True, capture_output=True)
        (c.output / f"{label}.log").write_text(result.stdout)
        (c.output / f"{label}.err").write_text(result.stderr)
        row = report(label, tokens, c.budget, result.stdout, result.stderr, result.returncode, samples)
        failed |= row["status"] == "error"
        with (c.output / "report.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(row, flush=True)
    if failed:
        raise SystemExit("One or more cases failed; inspect the corresponding .err files.")


if __name__ == "__main__":
    main(tyro.cli(Sweep))
