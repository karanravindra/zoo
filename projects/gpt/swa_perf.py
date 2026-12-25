"""Offline SWA study measurements. All timings are eager, batch one, bf16 autocast."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro

from config import Config
from data import load_meta, load_tokenizer, tokens_dir
from loading import load_scoring_model
from zoo.data.text import Shards
from zoo.paths import RUNS_ROOT

ROOT = Path(os.environ.get("ROOT", "/mnt/ai/zoo/runs/gpt-swa/20261221"))


@dataclass(kw_only=True)
class Args:
    run_id: str


def stop():
    if (ROOT / "STOP").exists():
        raise SystemExit(f"stopped: {ROOT / 'STOP'}")


def cache_bytes(cache):
    # Count unique underlying allocations; MLA latent and kr can share storage.
    stores = {}
    kv = {"k", "v", "latent", "kr"}
    for entry in cache:
        for key, value in entry.items():
            if key in kv and isinstance(value, torch.Tensor):
                s = value.untyped_storage()
                stores[(s.data_ptr(), s.nbytes())] = s.nbytes()
    return sum(stores.values())


def benchmark(net, cfg):
    device = torch.device("cuda")
    # Leave room for a fixed 32-token decode and stay inside the trained context.
    n = min(512, cfg.block_size - 32)
    if n < 1:
        raise ValueError("block_size must exceed 32")
    prompt = torch.full((1, n), cfg.eot_id, device=device, dtype=torch.long)
    token = torch.full((1, 1), cfg.eot_id, device=device, dtype=torch.long)
    # Avoid artificial document boundaries in the synthetic prompt.
    prompt.fill_(0)
    token.fill_(0)
    def prefill():
        cache = [{} for _ in net.blocks]
        hidden = net(prompt, cache)
        F.linear(hidden[:, -1:], net.classifier_weight)
        return cache

    def decode(cache):
        hidden = net(token, cache)
        F.linear(hidden[:, -1:], net.classifier_weight)

    for _ in range(2):
        c = prefill()
        decode(c)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    prefill_times, decode_times = [], []
    for _ in range(3):
        stop()
        torch.cuda.synchronize()
        start = time.perf_counter()
        c = prefill()
        torch.cuda.synchronize()
        prefill_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        for _ in range(32):
            decode(c)
        torch.cuda.synchronize()
        decode_times.append((time.perf_counter() - start) / 32)
    p, d = float(np.median(prefill_times)), float(np.median(decode_times))
    out = {
        "prefill_tokens": n, "decode_tokens": 32,
        "prefill_latency_ms": 1000 * p, "prefill_tokens_per_s": n / p,
        "decode_latency_ms_per_token": 1000 * d, "decode_tokens_per_s": 1 / d,
        "kv_storage_bytes_after_decode": cache_bytes(c),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "decode_recomputes_prefix": int(bool(cfg.register_count)),
    }
    # One bounded prefill profile, outside the timings. CPU event names identify
    # dispatched attention operations; kernel time is inclusive and may overlap.
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            prefill()
            torch.cuda.synchronize()
        ev = [e for e in prof.key_averages() if any(s in e.key.lower() for s in ("attention", "flash", "flex"))]
        out["attention_profile_event_count"] = sum(e.count for e in ev)
        out["attention_profile_device_us_inclusive"] = sum(getattr(e, "device_time_total", 0) for e in ev)
    except (RuntimeError, NotImplementedError) as exc:
        print(f"attention profiler unavailable: {exc}", flush=True)
    return out


def token_byte_lengths(ids, tokenizer, eot_id):
    """Decoded byte lengths of the target tokens, with EOT charged no bytes."""
    unique, inverse = np.unique(ids, return_inverse=True)
    lengths = np.array(
        [0 if int(token) == eot_id else len(tokenizer.decode([int(token)])) for token in unique],
        dtype=np.int64,
    )
    return lengths[inverse]


def document_slices(ids, nll, eot_id, factor, target_bytes):
    """Attribute each target, including the closing EOT, to its document."""
    count = len(nll)
    ends = np.flatnonzero(ids[:count + 1] == eot_id)
    out = {}
    if len(ends) < 2:
        return out
    # The document ending at ends[0] has no preceding EOT in the prefix.
    # Leave it and the final incomplete document out, as evals.slice_report does.
    doc = np.searchsorted(ends, np.arange(1, count + 1), side="left")
    lengths = np.diff(np.r_[-1, ends])
    keep = (doc >= 1) & (doc < len(ends))
    bins = np.digitize(lengths, [256, 512, 1024, 2048])
    for i, label in enumerate(("lt256", "256_511", "512_1023", "1024_2047", "ge2048")):
        mask = keep & (bins[np.minimum(doc, len(ends) - 1)] == i)
        if mask.any():
            out[f"val_doclen_{label}_tokens"] = int(mask.sum())
            out[f"val_doclen_{label}_bpb_corpus_byte_ratio"] = float(nll[mask].mean() * factor)
            byte_count = int(target_bytes[mask].sum())
            out[f"val_doclen_{label}_bytes"] = byte_count
            if byte_count:
                out[f"val_doclen_{label}_bpb"] = float(nll[mask].sum() / math.log(2) / byte_count)
    return out


def validation(net, cfg):
    source = "fineweb-edu-5b"
    root = tokens_dir(cfg.tokenizer, cfg.vocab_size, source)
    meta = load_meta(root, "validation")
    if meta["vocab_size"] != cfg.vocab_size or meta["eot_id"] != cfg.eot_id:
        raise ValueError("validation vocabulary or EOT does not match the checkpoint")
    if meta.get("source", source) != source or not meta.get("tokens_include_eot", False):
        raise ValueError("validation metadata does not describe the expected EOT-delimited source")
    shards = Shards(root / "validation", meta=meta)
    if len(shards) != meta["length"]:
        raise ValueError("validation shard length disagrees with metadata")
    # A fixed prefix of the cached validation corpus; windows cover it once.
    windows = min(max(1, 65536 // cfg.block_size), (len(shards) - 1) // cfg.block_size)
    count = windows * cfg.block_size
    if not count:
        raise ValueError("validation corpus is shorter than one model window")
    ids = np.asarray(shards[:count + 1], dtype=np.int64)
    losses = []
    for start in range(0, count, cfg.block_size):
        stop()
        x = torch.from_numpy(ids[start:start + cfg.block_size].copy()).unsqueeze(0).cuda()
        y = torch.from_numpy(ids[start + 1:start + cfg.block_size + 1].copy()).cuda()
        logits = F.linear(net(x), net.classifier_weight).float().squeeze(0)
        losses.append(F.cross_entropy(logits, y, reduction="none").cpu().numpy())
    nll = np.concatenate(losses)
    target_bytes = token_byte_lengths(ids[1:], load_tokenizer(cfg), meta["eot_id"])
    factor = meta["length"] / meta["num_bytes"] / math.log(2)
    byte_count = int(target_bytes.sum())
    out = {"val_tokens": count, "val_bytes": byte_count, "val_bpb_corpus_byte_ratio": float(nll.mean() * factor)}
    if byte_count:
        out["val_bpb"] = float(nll.sum() / math.log(2) / byte_count)
    for a, b in cfg.position_buckets():
        part = nll.reshape(-1, cfg.block_size)[:, a:b]
        pos_bytes = int(target_bytes.reshape(-1, cfg.block_size)[:, a:b].sum())
        out[f"val_pos_{a}_{b}_bpb_corpus_byte_ratio"] = float(part.mean() * factor)
        out[f"val_pos_{a}_{b}_tokens"] = part.size
        out[f"val_pos_{a}_{b}_bytes"] = pos_bytes
        if pos_bytes:
            out[f"val_pos_{a}_{b}_bpb"] = float(part.sum() / math.log(2) / pos_bytes)
    out.update(document_slices(ids, nll, meta["eot_id"], factor, target_bytes))
    return out


def training_stats(run, cfg, step):
    out = {
        "train_steps": step, "train_tokens_estimate": step * cfg.global_batch,
        "train_params": cfg.n_params, "train_active_params": cfg.n_params_active,
        "train_flops_per_token_estimate": cfg.train_flops_per_token,
        "train_flops_estimate": step * cfg.global_batch * cfg.train_flops_per_token,
    }
    path = run / "csv" / "metrics.csv"
    if path.exists():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        speeds = [float(r["perf/steps_per_s"]) for r in rows if r.get("perf/steps_per_s")]
        if speeds:
            out["train_steps_per_s_median"] = float(np.median(speeds))
            out["train_tokens_per_s_median_estimate"] = float(np.median(speeds) * cfg.global_batch)
            out["train_speed_samples"] = len(speeds)
    return out


def main(args):
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        raise ValueError("run-id must be a single directory name")
    stop()
    outpath = ROOT / "evals" / args.run_id / "perf.json"
    if outpath.is_file():
        print(f"skipping completed {outpath}")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for comparable performance measurements")
    run = RUNS_ROOT / "gpt" / args.run_id
    ckpt = run / "checkpoints" / "last.ckpt"
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    step = int(checkpoint["global_step"])
    train_cfg = Config.from_dict(checkpoint["hyper_parameters"]["cfg"])
    del checkpoint
    result = training_stats(run, train_cfg, step)
    model = load_scoring_model(ckpt, "cuda")
    net, cfg = model.net, model.cfg
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        result.update(benchmark(net, cfg))
        result.update(validation(net, cfg))
    stop()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".perf-", suffix=".json", dir=outpath.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        stop()
        os.replace(tmp, outpath)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"wrote {outpath}")


if __name__ == "__main__":
    main(tyro.cli(Args))
