"""Build what the other commands read: the cached latents (`prepare`), the cached pixels (`images`) and the faces folder (`faces`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numpy.lib.format import open_memmap
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import FacesConfig, PixelsConfig, PrepareConfig
from data import Images, dataset_root, is_ae_ckpt, latent_dir, list_images, pixel_dir

from zoo.utils.device import get_device


def resolve_vae(vae: str) -> str:
    """An `ae` checkpoint is named by its absolute path (what a DiT checkpoint remembers); a Hub id is left alone."""
    if not is_ae_ckpt(vae):
        return vae
    if not Path(vae).is_file():
        raise SystemExit(f"{vae}: no such checkpoint")
    return str(Path(vae).resolve())


def _write_meta(out: Path, meta: dict) -> None:
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(out / "meta.json")


@torch.no_grad()
def prepare_latents(cfg: PrepareConfig) -> Path:
    """Encode the images into `latents.npy` (N, 1 or 2, C, H, W) float16: each image's latent, plus its mirror's with `--mirror encode`, in the order of
    `index.parquet` (a fixed shuffle, so any prefix is a fair sample of the classes and splits). `meta.json` counts how many rows
    are `done`; a run continues from there up to `--limit`, so the cache grows incrementally and an interrupted run resumes.
    The first batch of each run is decoded back and its PSNR printed, as a check on the precision."""
    out = latent_dir(cfg.vae, cfg.size, cfg.dataset)
    if (out / "meta.json").exists() and not cfg.force:
        meta = json.loads((out / "meta.json").read_text())
        index = pl.read_parquet(out / "index.parquet")
        done = meta.get("done", len(index))  # a cache from before `done` existed is complete
    else:
        index, classes = list_images(dataset_root(cfg.dataset))
        index = index.sample(fraction=1.0, shuffle=True, seed=0)
        out.mkdir(parents=True, exist_ok=True)
        (out / "latents.npy").unlink(missing_ok=True)
        index.write_parquet(out / "index.parquet")
        meta, done = {"vae": cfg.vae, "dataset": cfg.dataset, "classes": classes, "count": len(index), "size": cfg.size, "mirror": "none" if cfg.mirror == "auto" else cfg.mirror}, 0
    mirror = meta.get("mirror", "encode")  # a cache from before the flag always had mirrors
    if cfg.mirror not in ("auto", mirror):
        raise SystemExit(f"this cache was made with --mirror {mirror}: continue with that (or leave it out), or --force to start over")
    target = len(index) if cfg.limit <= 0 else min(cfg.limit, len(index))
    if done >= target:
        print(f"{out} already holds {done} of {len(index)} images (--limit {target})")
        return out

    device = get_device()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.dtype]
    own = is_ae_ckpt(cfg.vae)
    if own:  # our tokenizer: (B, K, C) tokens, kept as a (B, C, s, s) grid with s * s = K; fp32, it is small
        from ae import LitAE

        from zoo.training import load_module

        dtype = torch.float32
        net = load_module(LitAE, cfg.vae).net.to(device).requires_grad_(False)  # EMA weights
        side = math.isqrt(net.encoder.num_tokens)
        if side * side != net.encoder.num_tokens:
            raise SystemExit(f"the tokenizer has {net.encoder.num_tokens} tokens: not a square grid")
        encoder = lambda x: net.encode(x).transpose(1, 2).reshape(len(x), -1, side, side)  # noqa: E731
        decode = lambda z: net.decode(z.flatten(2).transpose(1, 2), (cfg.size, cfg.size))  # noqa: E731
        meta |= {"layout": "tokens"}
    else:
        from diffusers import AutoencoderDC

        ae = AutoencoderDC.from_pretrained(cfg.vae, torch_dtype=dtype).to(device).eval().requires_grad_(False)
        ae.encoder.to(memory_format=torch.channels_last)
        encoder = torch.compile(ae.encoder, dynamic=False) if cfg.compile else ae.encoder  # fuses the norms' permutes: the encoder is memory-bound at 512x512
        decode = lambda z: ae.decode(z).sample  # noqa: E731
    loader = DataLoader(Images(index["path"].to_list()[done:target], cfg.size), batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda", prefetch_factor=2 if cfg.num_workers else None)
    latents = open_memmap(out / "latents.npy", mode="r+") if (out / "latents.npy").exists() else None
    i, first = done, True
    for step, x in enumerate(tqdm(loader, desc=f"encode {done}->{target}"), 1):
        x = x.to(device, non_blocking=True).to(dtype) / 127.5 - 1
        x = x if own else x.contiguous(memory_format=torch.channels_last)
        b = len(x)
        if mirror == "encode":
            z = encoder(torch.cat([x, x.flip(-1)]))  # one pass for the images and their mirrors
            z, zm = z[:b], z[b:]
        else:
            z, zm = encoder(x), None
        if first:
            def psnr(latent: torch.Tensor, target: torch.Tensor) -> float:
                rec = decode(latent).float().clamp(-1, 1)
                return 10 * math.log10(4 / (rec - target.float()).square().mean().item())

            p = psnr(z, x)
            print(f"first batch: latent {tuple(z.shape[1:])}, reconstruction PSNR {p:.1f} dB (images in [-1, 1])")
            if not torch.isfinite(z).all() or p < 10 * math.log10(4 / 0.05):
                raise SystemExit(f"the {cfg.dtype} encode looks broken (non-finite latents or a poor reconstruction): try --dtype fp32")
            if not own:
                del ae.decoder  # not needed again: frees its weights for the encoder's activations
            first = False
        stacked = torch.stack([z] if zm is None else [z, zm], dim=1).to(torch.float16).cpu().numpy()  # (B, 1 or 2, C, H, W): the image, then its mirror
        if latents is None:
            latents = open_memmap(out / "latents.npy", mode="w+", dtype=np.float16, shape=(len(index), *stacked.shape[1:]))
            meta |= {"latent_channels": z.shape[1], "latent_size": z.shape[2]}
        latents[i : i + b] = stacked
        i += b
        if step % 50 == 0:  # progress survives an interruption
            latents.flush()
            _write_meta(out, meta | {"done": i})
    latents.flush()
    _write_meta(out, meta | {"done": i})
    print(f"{out} holds {i} of {len(index)} images ({meta['latent_channels']}x{meta['latent_size']}x{meta['latent_size']} latents at {cfg.size} px, mirrors: {mirror})")
    return out


def prepare_pixels(cfg: PixelsConfig) -> Path:
    """Every image (in `list_images` order) as uint8 (N, 3, size, size) in `pixels.npy`, with `index.parquet` beside it (path, split, label)."""
    out = pixel_dir(cfg.size, cfg.dataset)
    index, _ = list_images(dataset_root(cfg.dataset))
    if (out / "meta.json").exists() and not cfg.force:
        print(f"{out} exists ({json.loads((out / 'meta.json').read_text())['count']} images): --force rebuilds it")
        return out
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    pixels = open_memmap(tmp / "pixels.npy", mode="w+", dtype=np.uint8, shape=(len(index), 3, cfg.size, cfg.size))
    loader = DataLoader(Images(index["path"].to_list(), cfg.size), batch_size=64, num_workers=cfg.num_workers)
    done = 0
    for batch in tqdm(loader, desc=f"decoding to {cfg.size} px"):
        pixels[done : done + len(batch)] = batch.numpy()
        done += len(batch)
    pixels.flush()
    index.write_parquet(tmp / "index.parquet")
    (tmp / "meta.json").write_text(json.dumps({"count": len(index), "size": cfg.size}))
    if out.exists():
        import shutil

        shutil.rmtree(out)
    tmp.rename(out)
    print(f"Wrote {out} ({pixels.nbytes / 1e9:.1f} GB)")
    return out


def export_faces(cfg: FacesConfig) -> Path:
    """CelebA-HQ and FFHQ as one image folder, `<out>/<split>/<celeba_hq|ffhq>/*.png`, at `cfg.size` px (the layout `list_images` reads)."""
    import glob
    import io
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    out = dataset_root(cfg.out)
    if (out / "meta.json").exists() and not cfg.force:
        print(f"{out} exists: --force rebuilds it")
        return out
    import tempfile

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out.parent, prefix=out.name + ".tmp-"))  # its own folder: a second run never touches another's work in progress
    jobs: list = []  # (destination, source file path | (parquet path, row))

    def fit(img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        return img if img.size == (cfg.size, cfg.size) else img.resize((cfg.size, cfg.size), Image.Resampling.BICUBIC)  # antialiased when shrinking

    for split, src in (("train", "train"), ("test", "val")):  # CelebA-HQ's own split: its val folder is the test set
        for f in sorted(glob.glob(f"{cfg.celeba}/{src}/*/*.jpg")):
            jobs.append((tmp / split / "celeba_hq" / (Path(f).stem + ".png"), f))
    shards = sorted(glob.glob(f"{cfg.ffhq}/*.parquet"))
    rows = [pl.scan_parquet(s).select(pl.len()).collect().item() for s in shards]
    total, row = sum(rows), 0
    for shard, n in zip(shards, rows):
        for i in range(n):
            jobs.append((tmp / ("train" if row < total - cfg.ffhq_test else "test") / "ffhq" / f"{row:05d}.png", (shard, i)))
            row += 1
    for dst in {j[0].parent for j in jobs}:
        dst.mkdir(parents=True, exist_ok=True)

    def write(job_batch) -> int:
        cache: dict = {}
        for dst, src in job_batch:
            if isinstance(src, str):
                img = Image.open(src)
            else:
                shard, i = src
                if shard not in cache:
                    cache.clear()
                    cache[shard] = pl.read_parquet(shard)["image"].to_list()
                img = Image.open(io.BytesIO(cache[shard][i]["bytes"]))
            fit(img).save(dst)
        return len(job_batch)

    # a batch per task keeps one parquet shard decoded at a time: the jobs are in shard order
    chunks = [jobs[k : k + 500] for k in range(0, len(jobs), 500)]
    with ThreadPoolExecutor(cfg.num_workers) as pool:
        for _ in tqdm(pool.map(write, chunks), total=len(chunks), desc=f"writing {len(jobs)} images"):
            pass
    counts = {s: sum(1 for j in jobs if j[0].parts[-3] == s) for s in ("train", "test")}
    (tmp / "meta.json").write_text(json.dumps({"size": cfg.size, "counts": counts, "sources": {"celeba_hq": cfg.celeba, "ffhq": cfg.ffhq}}))
    written = sum(1 for _ in tmp.rglob("*.png"))
    if written != len(jobs):
        raise SystemExit(f"{tmp} holds {written} images, expected {len(jobs)}: not moving it into place")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print(f"Wrote {out}: {counts}")
    return out
