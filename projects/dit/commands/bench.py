"""`cli.py bench`: how long one training step of the tokenizer takes under each MoE variant, on the real shapes. The step is the network's forward and backward under bf16 autocast and the
reconstruction losses (L1, and the edge loss with `--edge-weight`, plus the balance loss with token routing); with `--full` also LPIPS, gradient clipping, the optimizer (AdamW, or with `--optimizer muon`
Muon in the `--muon-impl` implementation, so `--full --optimizer muon --muon-impl torch` against `--muon-impl batched` times the optimizer in the step) and the EMA update, so that it
matches a real training step (not its data loader or logging). The losses are compiled as in training (`compile` and `compile_loss`), and cuDNN's autotuner follows `--benchmark`.
The timings are printed and appended to the CSV at `--out`; nothing goes to W&B."""

from __future__ import annotations

import csv
import dataclasses
import gc
import time

import torch
import torch.nn.functional as F

from ae import TiTok
from config import BenchConfig
from optim.tokenizer import build_optimizer

from zoo.nn.image import build_lpips, edge_loss
from zoo.training import compile_, muon_class

VARIANTS = {
    "dense": dict(moe_experts=0),
    "token-triton": dict(moe_routing="token", moe_impl="triton"),
    "token-dense": dict(moe_routing="token", moe_impl="dense"),
    "expert": dict(moe_routing="expert"),
}


def append_csv(cfg: BenchConfig, rows: list[tuple]) -> None:
    """Append one row per variant, with the settings that change the timings."""
    settings = {k: getattr(cfg, k) for k in ("batch_size", "size", "width", "depth", "heads", "patch_size", "num_tokens", "num_reads", "refine_width", "steps", "full", "optimizer", "muon_impl", "compile", "compile_loss", "benchmark")}
    settings = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": torch.cuda.get_device_name()} | settings
    columns = [*settings, "variant", "params_m", "ms_per_step", "steps_per_s", "peak_gib"]
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    new = not cfg.out.exists()
    with cfg.out.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(columns)
        writer.writerows([*settings.values(), *row] for row in rows)


def bench(cfg: BenchConfig) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("bench needs a CUDA GPU")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name()}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    if free < 0.5 * total:
        raise SystemExit("another process is using more than half of the GPU: its timings would be wrong and this could run it out of memory. Stop it first.")
    unknown = [v for v in cfg.variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; choose from {list(VARIANTS)}")
    torch.backends.cudnn.benchmark = cfg.benchmark and not cfg.deterministic  # as `make_trainer` sets it
    x = torch.randn(cfg.batch_size, 3, cfg.size, cfg.size, device="cuda").clamp(-1, 1)
    rows = []
    for name in cfg.variants:
        kw = {"moe_experts": cfg.moe_experts or 2, **VARIANTS[name]}
        c = dataclasses.replace(cfg, **kw)
        torch.manual_seed(0)
        net = TiTok(c).cuda().train()
        if c.compile:
            compile_(net)
        routed = bool(c.moe_experts) and c.moe_routing == "token"
        wrap = (lambda f: torch.compile(f, dynamic=False)) if c.compile and c.compile_loss else (lambda f: f)
        edge = wrap(edge_loss)
        lpips_fn = wrap(build_lpips(c.lpips_net, "cuda")) if cfg.full and c.lpips_weight > 0 and c.lpips_net != "none" else None
        params = list(net.parameters())
        opt = build_optimizer(net, c) if cfg.full else None
        shadow = [p.detach().clone() for p in params] if cfg.full and c.ema > 0 else None

        def step() -> None:
            with torch.autocast("cuda", torch.bfloat16):  # Lightning's bf16-mixed wraps the whole training step
                out = net(x, moe_stats=True) if routed else net(x)
                recon, balance = (out[0], out[1]) if routed else (out, 0.0)
                recon = recon.float()
                loss = F.l1_loss(recon, x) + c.moe_aux * balance
                if lpips_fn is not None:
                    loss = loss + c.lpips_weight * lpips_fn(recon, x).mean()
                if c.edge_weight > 0:
                    loss = loss + c.edge_weight * edge(recon, x)
            loss.backward()
            if opt is None:
                for p in params:
                    p.grad = None
                return
            if c.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, c.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if shadow is not None:
                torch._foreach_lerp_(shadow, [p.detach() for p in params], 1 - c.ema)

        for _ in range(cfg.warmup_steps):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(cfg.steps):
            step()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / cfg.steps
        params = sum(p.numel() for p in net.parameters()) / 1e6
        rows.append((name, params, ms, 1000 / ms, torch.cuda.max_memory_allocated() / 2**30))
        if cfg.profile:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    step()
                torch.cuda.synchronize()
            print(f"\n--- {name}: most expensive CUDA kernels over 5 steps")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12, max_name_column_width=70))
        del net, step, opt, shadow, lpips_fn
        gc.collect()
        torch.cuda.empty_cache()
    base = rows[0][2]
    optimizer = "AdamW" if cfg.optimizer == "adamw" else f"Muon ({muon_class(cfg.muon_impl)[1]}) + AdamW"
    print(f"\nbatch {cfg.batch_size}, {cfg.size} px, {cfg.steps} steps each, compile={cfg.compile}, compile_loss={cfg.compile_loss}, cudnn.benchmark={cfg.benchmark}, " + (f"full step (LPIPS, clip, {optimizer}, EMA)" if cfg.full else "network and L1/edge losses only"))
    print(f"{'variant':14s} {'params':>8s} {'ms/step':>9s} {'steps/s':>8s} {'vs first':>9s} {'peak GiB':>9s}")
    for name, params, ms, sps, mem in rows:
        print(f"{name:14s} {params:7.1f}M {ms:9.1f} {sps:8.2f} {ms / base:8.2f}x {mem:9.1f}")
    append_csv(cfg, rows)
    print(f"Appended to {cfg.out}")
