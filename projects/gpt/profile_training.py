"""Offline synthetic GPT training-step profiler, not an end-to-end training benchmark.

No corpus, checkpoints, Lightning trainer, or W&B are used. The model and loss,
optimizer, scheduler and EMA come from the training implementation. Trace collection
is a separate, optional window after the unprofiled measurements. CUDA graph replay
and kernel selection must be verified in the resulting trace, not inferred here.
The L12 defaults use peak LR 0.0013 scaled by (256 / dim), with no LR warmup;
--warmup-steps separately controls the untimed execution warmup.
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import torch
import tyro
from config import Config
from pretrain import LitGPT
from registers import expanded_length
from zoo.training import EMA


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


def validate(c: ProfileConfig) -> None:
    m = c.model
    if min(c.warmup_steps, c.windows, c.steps_per_window, c.batch_pool, c.mean_doc_tokens) < 1:
        raise ValueError("warmup_steps, windows, steps_per_window, batch_pool and mean_doc_tokens must be positive")
    if c.trace_steps < 0 or (c.trace_steps > 0) != (c.trace_path is not None):
        raise ValueError("set both a positive trace_steps and trace_path, or neither")
    if c.trace_path is not None and c.trace_path.exists():
        raise ValueError("trace_path already exists; choose a new path")
    if m.devices != 1 or m.batch_size < 1 or m.block_size < 1 or m.global_batch < 1:
        raise ValueError("this harness needs one device and positive batch and context sizes")
    if m.grad_accum < 1:
        raise ValueError("global_batch must be at least one micro-batch")
    if m.vocab_size < 2 or not 0 <= m.eot_id < m.vocab_size:
        raise ValueError("vocab_size must be >= 2 and eot_id must be in vocabulary")
    if m.precision not in ("bf16-mixed", "32-true"):
        raise ValueError("supported precision values are bf16-mixed and 32-true")
    if m.fp8 != "off" and m.precision != "bf16-mixed":
        raise ValueError("FP8 requires bf16-mixed")
    if m.untie_step:
        raise ValueError("untie_step is not implemented by this standalone harness")
    if c.fused_adamw and m.optimizer != "adamw":
        raise ValueError("fused_adamw requires the AdamW optimizer")


def synthetic_batches(c: ProfileConfig) -> torch.Tensor:
    """Deterministic packed windows; non-boundary tokens never equal EOT."""
    m = c.model
    g = torch.Generator().manual_seed(m.seed)
    shape = (c.batch_pool, m.batch_size, m.block_size + 1)
    ids = torch.randint(m.vocab_size - 1, shape, generator=g)
    ids += (ids >= m.eot_id).long()
    boundaries = torch.rand(shape, generator=g) < 1 / c.mean_doc_tokens
    ids[boundaries] = m.eot_id
    return ids


def make_ema(m: Config) -> EMA | None:
    """Use the same optional EMA implementation selected by training."""
    return EMA(m.ema, fast=m.fast_ema) if m.ema > 0 else None


def enable_fused_adamw(opt: torch.optim.AdamW) -> None:
    # Keep the scheduler's optimizer and groups. Select the backend before
    # AdamW initializes state (including its device step tensors).
    if not isinstance(opt, torch.optim.AdamW) or opt.state:
        raise ValueError("expected a fresh AdamW optimizer")
    for group in opt.param_groups:
        group.update(fused=True, foreach=False)


def summarize(seconds: list[float], steps: int, tokens: int) -> dict:
    latency = [s / steps for s in seconds]
    median = statistics.median(latency)
    return {
        "window_seconds": seconds,
        "ms_per_step_median": median * 1000,
        "ms_per_step_min": min(latency) * 1000,
        "ms_per_step_max": max(latency) * 1000,
        "tokens_per_second_median": tokens / median,
        "tokens_per_step": tokens,
        "timed_optimizer_steps": steps * len(seconds),
        "timed_tokens": steps * len(seconds) * tokens,
    }


def trace_summary(events: list[dict], steps: int) -> dict:
    """Union of CUDA kernel intervals on the single device, excluding profiler tails."""
    times = Counter()
    intervals = []
    launches = 0
    for e in events:
        if e.get("cat") == "cuda_runtime" and e.get("name") == "cudaGraphLaunch":
            launches += 1
        if e.get("cat") == "kernel":
            intervals.append((e["ts"], e["ts"] + e["dur"]))
            times[e["name"]] += e["dur"] / (1000 * steps)
    if not intervals:
        return {"cuda_graph_launches": launches, "kernel_count": 0}
    intervals.sort()
    start = end = intervals[0][0]
    busy = 0
    for lo, hi in intervals:
        busy += max(0, hi - max(lo, end))
        end = max(end, hi)
    return {
        "cuda_graph_launches": launches,
        "kernel_count": len(intervals),
        "kernel_span_ms_per_step": (end - start) / (1000 * steps),
        "kernel_busy_fraction_within_span": busy / (end - start) if end > start else None,
        "top_kernels_ms_per_step": dict(times.most_common(15)),
    }


def metadata() -> dict:
    def package(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    def command(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    return {
        "git_commit": command(["git", "rev-parse", "HEAD"]),
        "git_status": command(["git", "status", "--short"]),
        "gpu_info": command(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,clocks.sm,temperature.gpu", "--format=csv"]),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "packages": {n: package(n) for n in ("lightning", "triton", "torchao", "cut-cross-entropy")},
    }


def dynamo_counters() -> dict | None:
    """Process-wide Dynamo counters, if exposed by this PyTorch version."""
    try:
        from torch._dynamo.utils import counters

        return {
            "unique_graphs": counters["stats"]["unique_graphs"],
            "graph_breaks": dict(counters["graph_break"]),
        }
    except (ImportError, AttributeError, KeyError, TypeError):
        return None


def counter_delta(before: dict | None, after: dict | None) -> dict | None:
    if before is None or after is None:
        return None
    keys = before["graph_breaks"].keys() | after["graph_breaks"].keys()
    return {
        "unique_graphs": after["unique_graphs"] - before["unique_graphs"],
        "graph_breaks": {k: after["graph_breaks"].get(k, 0) - before["graph_breaks"].get(k, 0)
                         for k in keys if after["graph_breaks"].get(k, 0) != before["graph_breaks"].get(k, 0)},
    }


def expanded_positions(m: Config) -> int:
    # Older model configurations have no register support.
    length = expanded_length(m, m.block_size) if hasattr(m, "register_count") else m.block_size
    return m.batch_size * m.grad_accum * length


def main(c: ProfileConfig) -> None:
    if c.show_model_config:
        print(json.dumps(asdict(c.model), indent=2, default=str))
        return
    validate(c)
    if not c.run:
        raise SystemExit("Pass --run to execute synthetic training steps; --help lists options.")
    if not torch.cuda.is_available():
        raise SystemExit("This profiling harness requires CUDA.")
    started = time.perf_counter()
    m = c.model
    torch.manual_seed(m.seed)
    torch.set_float32_matmul_precision(m.matmul_precision)
    torch.backends.cudnn.benchmark = m.benchmark and not m.deterministic
    torch.use_deterministic_algorithms(m.deterministic)
    batches = synthetic_batches(c).to("cuda")
    module = LitGPT(asdict(m)).cuda().train()
    if c.fast_norm:
        from training_norm import enable_training_norms

        enable_training_norms(module.net)
    total_steps = c.warmup_steps + c.windows * c.steps_per_window + c.trace_steps
    trainer = SimpleNamespace(estimated_stepping_batches=total_steps, global_step=0)
    module.trainer = trainer
    module.setup("fit")
    configured = module.configure_optimizers()
    opt = configured["optimizer"]
    if c.fused_adamw:
        enable_fused_adamw(opt)
    scheduler = configured["lr_scheduler"]["scheduler"]
    ema = make_ema(m)
    if ema:
        ema.on_fit_start(trainer, module)
    index = 0
    finite = torch.ones((), device="cuda", dtype=torch.bool)
    counters_before = dynamo_counters()

    def step() -> None:
        nonlocal index, finite
        opt.zero_grad(set_to_none=True)
        for _ in range(m.grad_accum):
            batch = batches[index % c.batch_pool]
            index += 1
            with torch.profiler.record_function("gpt_forward_loss"):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=m.precision == "bf16-mixed"):
                    if m.moe_experts:
                        loss, balance, _ = module.lm_loss(batch, moe=True)
                        loss = loss + m.moe_aux * balance
                    else:
                        loss = module.lm_loss(batch)
                    loss = loss / m.grad_accum
                    finite.logical_and_(torch.isfinite(loss.detach()))
            with torch.profiler.record_function("gpt_backward"):
                loss.backward()
        with torch.profiler.record_function("gpt_clip_optimizer_scheduler"):
            if m.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(module.parameters(), m.grad_clip)
            opt.step()
            scheduler.step()
        trainer.global_step += 1
        if ema:
            with torch.profiler.record_function("gpt_ema"):
                ema.on_train_batch_end(trainer, module, None, None, 0)

    def check_finite() -> None:
        if not finite.item():
            raise RuntimeError("Nonfinite loss detected; profiling results are invalid.")

    torch.cuda.synchronize()
    warm_start = time.perf_counter()
    for _ in range(c.warmup_steps):
        step()
    torch.cuda.synchronize()
    warm_seconds = time.perf_counter() - warm_start
    check_finite()
    setup_and_warmup_seconds = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    counters_warm = dynamo_counters()
    windows = []
    timing_start_unix = time.time()
    for _ in range(c.windows):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(c.steps_per_window):
            step()
        torch.cuda.synchronize()
        windows.append(time.perf_counter() - start)
        check_finite()
    timing_end_unix = time.time()
    counters_after = dynamo_counters()
    timing = summarize(windows, c.steps_per_window, m.batch_size * m.block_size * m.grad_accum)
    positions = expanded_positions(m)
    timing["theoretical_expanded_positions_per_step"] = positions
    timing["theoretical_expanded_positions_per_second_median"] = positions / (timing["ms_per_step_median"] / 1000)
    result = {
        "config": asdict(c),
        "environment": metadata(),
        "scope": "synthetic GPU-resident batches; forward/loss, backward, clipping, optimizer, scheduler, optional EMA and finite-loss bookkeeping included; no data loader, Lightning loop, stats, logging, validation or checkpointing",
        "warmup_seconds": warm_seconds,
        "setup_and_warmup_seconds": setup_and_warmup_seconds,
        "timing": timing,
        "timing_start_unix": timing_start_unix,
        "timing_end_unix": timing_end_unix,
        "micro_batches_per_step": m.grad_accum,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "compiled_network_requested": m.compile,
        "compiled_network_wrapper_present": getattr(module.net, "_compiled_call_impl", None) is not None,
        "compiled_scope": "network module call only; loss, backward, optimizer, scheduler and EMA are outside the network wrapper and may have independent compilation",
        "dynamo_counter_delta_warmup_and_timing": counter_delta(counters_before, counters_after),
        "dynamo_counter_delta_timing": counter_delta(counters_warm, counters_after),
        "dynamo_counters_note": "process-wide diagnostic counters, not proof of compiled execution or CUDA graph replay; inspect a trace",
        "model_parameters": sum(p.numel() for p in module.net.parameters()),
        "cuda_graphs_requested": bool(m.compile and m.grad_accum == 1 and (not m.moe_experts or m.moe_impl == "triton" or (m.moe_impl == "auto" and m.precision == "bf16-mixed"))),
        "loss_impl": module.loss_impl,
    }
    print(json.dumps(result, indent=2, default=str), flush=True)
    if c.trace_steps:
        # Exclusive creation avoids replacing a previous trace.
        with c.trace_path.open("x") as f:
            pass
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(c.trace_steps):
                step()
                prof.step()
            torch.cuda.synchronize()
        check_finite()
        prof.export_chrome_trace(str(c.trace_path))
        print(f"Trace written to {c.trace_path}; profiler timings are not the unprofiled throughput above.")
        if c.trace_path.suffix == ".json":
            events = json.loads(c.trace_path.read_text())["traceEvents"]
            print(json.dumps(trace_summary(events, c.trace_steps), indent=2))


if __name__ == "__main__":
    main(tyro.cli(ProfileConfig))
