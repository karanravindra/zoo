"""`rfid`: score finished tokenizer runs on the test split, into `<run dir>/rfid.json` and one CSV table. W&B only with `--wandb`."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from ae import LitAE
from config import AEConfig, RFIDConfig
from data import ImageData
from evals.rfid import FeatureStats, Inception, frechet_distance

from zoo.metrics import psnr, ssim
from zoo.nn.image import edge_loss, hf_power
from zoo.paths import RUNS_ROOT
from zoo.training import EMA
from zoo.utils.device import get_device


def write_table(path: Path, rows: list[dict]) -> None:
    """Merge `rows` into the CSV at `path` by run id: a run scored again replaces its row, the others stay."""
    table = {}
    if path.exists():
        with path.open(newline="") as f:
            table = {r["run"]: r for r in csv.DictReader(f)}
    table |= {r["run"]: r for r in rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in table.values() for k in r)))
        writer.writeheader()
        writer.writerows(table.values())


def push_rfid(d, project: str, scores: dict, ckpt: str) -> None:
    """Write a run's test metrics (`test/rfid`, `test/l1`...) into its W&B summary (the run must exist there); a failure is printed, and `rfid.json` has them."""
    try:
        import wandb

        with wandb.init(project=project, id=d.name, resume="must", dir=str(d)) as run:
            run.summary.update(scores)
            run.summary["test/rfid_ckpt"] = ckpt
    except Exception as e:  # noqa: BLE001
        print(f"{d.name}: not written to W&B ({type(e).__name__}: {str(e)[:120]}); rfid.json has it")


def rfid(cfg: RFIDConfig) -> None:
    device = get_device()
    dirs = [d for d in sorted(RUNS_ROOT.glob("*/*")) if (d / "config.json").exists() and json.loads((d / "config.json").read_text()).get("stage") == "ae"]
    if cfg.runs:
        dirs = [d for d in dirs if d.name in cfg.runs]
        missing = set(cfg.runs) - {d.name for d in dirs}
        if missing:
            raise SystemExit(f"no ae run with id {sorted(missing)} under {RUNS_ROOT}")
    autocast = torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")  # Lightning's bf16-mixed wraps `test_step`: the same precision, so these numbers match the ones `ae` logs (the net's bf16 output rounding costs a little SSIM; `ssim` itself is always fp32)
    inception, real, results = Inception(device), {}, []
    for d in dirs:
        meta = json.loads((d / "config.json").read_text())
        ckpts = [d / "checkpoints" / "last.ckpt"] if cfg.last else sorted((d / "checkpoints").glob("epoch=*.ckpt"), key=lambda p: int(p.stem.split("-")[0].split("=")[1]))  # by epoch number, not by name ("epoch=10" sorts before "epoch=4")
        if not ckpts or not ckpts[-1].exists():
            print(f"{d.name}: no checkpoint, skipped")
            continue
        ckpt = ckpts[-1]
        saved = d / "rfid.json"
        if saved.exists() and json.loads(saved.read_text()).get("ckpt") == ckpt.name and "test/hf_power" in json.loads(saved.read_text()) and not cfg.rescore:  # scored already: report it (and push it with --wandb)
            row = json.loads(saved.read_text())
            if cfg.wandb:
                push_rfid(d, meta["project"], {k: v for k, v in row.items() if k.startswith("test/")}, ckpt.name)
            results.append(row)
            print(f"{d.name} {row['name'] or '-':<14} {ckpt.name:<28} rFID {row['test/rfid']:7.2f}  (saved)")
            continue
        run_cfg = AEConfig.from_dict(meta["config"])
        run_cfg.batch_size, run_cfg.num_workers, run_cfg.dev = cfg.batch_size, 4, True
        module = LitAE(asdict(run_cfg))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        module.load_state_dict(state["state_dict"])
        try:
            EMA.load_from_checkpoint(ckpt).load_into(module)
        except KeyError:
            pass
        if not all(torch.isfinite(p).all() for p in module.parameters()):
            print(f"{d.name}: non-finite weights (a diverged run), skipped")
            continue
        module.to(device).eval()
        key = (run_cfg.dataset, run_cfg.size)
        if key not in real:  # the real test images' statistics, once per dataset and resolution
            dm = ImageData(run_cfg)
            dm.setup()
            stats = FeatureStats(device)
            for batch in dm.test_dataloader():
                with torch.no_grad(), autocast:
                    stats.update(inception(batch.to(device).float() / 127.5 - 1))
            real[key] = stats
        fake = FeatureStats(device)
        dm = ImageData(run_cfg)
        dm.setup()
        sums, n = {}, 0
        for batch in dm.test_dataloader():  # the metrics of `LitAE._eval_step` (per-image means over the split) and the Inception statistics, from one forward pass
            with torch.no_grad(), autocast:
                x = batch.to(device).float() / 127.5 - 1
                out = module.net(x).float()
                recon = out.clamp(-1, 1)
                got = {"l1": F.l1_loss(recon, x), "psnr": psnr(recon, x).mean(), "ssim": ssim(recon, x).mean(), "edge": edge_loss(recon, x), "hf_power": hf_power(recon, x)}
                got["loss"] = run_cfg.l1_weight * got["l1"]
                if run_cfg.lpips_net != "none":
                    got["lpips"] = module.lpips()(recon, x).mean()
                    got["loss"] = got["loss"] + run_cfg.lpips_weight * got["lpips"]
                for k, v in got.items():
                    sums[k] = sums.get(k, 0.0) + v.item() * len(x)
                n += len(x)
                fake.update(inception(out))
        score = frechet_distance(real[key], fake)
        scores = {f"test/{k}": v / n for k, v in sums.items()} | {"test/rfid": score}
        row = {"run": d.name, "name": run_cfg.name, "project": meta["project"], "ckpt": ckpt.name, "images": fake.n} | scores
        (d / "rfid.json").write_text(json.dumps(row, indent=2))
        if cfg.wandb:
            push_rfid(d, meta["project"], scores, ckpt.name)
        results.append(row)
        print(f"{d.name} {run_cfg.name or '-':<14} {ckpt.name:<28} rFID {score:7.2f}")
    if results:
        write_table(cfg.out, results)
    print(f"\n{len(results)} runs scored (test split, {results[0]['images'] if results else 0} images)" + (f", table in {cfg.out}" if results else ""))
