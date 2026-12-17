"""DiT data: AFHQv2 (or the faces folder) images encoded once by the frozen autoencoder (DC-AE), and the tags the tagger holds for them."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import lightning as L
import numpy as np
import polars as pl
import torch
from numpy.lib.format import open_memmap
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
from tqdm import tqdm

from config import AEConfig, Config, FacesConfig, PixelsConfig, PrepareConfig

from zoo.paths import DATA_ROOT
from zoo.utils.device import get_device

IMAGE_SIZE = 512  # the originals' size, and the default resolution
AFHQ = DATA_ROOT / "afhq_v2"


def dataset_root(dataset: str = "afhq_v2") -> Path:
    return AFHQ if dataset == "afhq_v2" else DATA_ROOT / dataset


def is_ae_ckpt(vae: str) -> bool:
    """`vae` names one of our own tokenizer checkpoints (a .ckpt path) rather than a Hub id."""
    return vae.endswith(".ckpt")


def latent_dir(vae: str, size: int = IMAGE_SIZE, dataset: str = "afhq_v2") -> Path:
    """One cache per resolution (the 512 px one keeps the plain name). Their rows are aligned: same shuffle, same order."""
    if is_ae_ckpt(vae):  # <run id>/checkpoints/<name>.ckpt -> ae-<run id>-<name>, whatever the path says
        p = Path(vae)
        name = re.sub(r"[^A-Za-z0-9._=-]+", "-", f"ae-{p.parent.parent.name}-{p.stem}").strip("-")
    else:
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", vae).strip("-")
    return dataset_root(dataset) / "latents" / (name if size == IMAGE_SIZE else f"{name}-{size}")


def list_images(root: Path | None = None) -> tuple[pl.DataFrame, list[str]]:
    """Every image as (path, split, label): `<root>/<split>/<class>/*.png` (default: AFHQv2). Paths are resolved, as the tagger stores them."""
    root = root or AFHQ
    classes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    rows = [(str(f.resolve()), split, label)
            for split in ("train", "test") for label, c in enumerate(classes) for f in sorted((root / split / c).glob("*.png"))]
    return pl.DataFrame(rows, schema=["path", "split", "label"], orient="row"), classes


class Images(Dataset):
    def __init__(self, paths: list[str], size: int = IMAGE_SIZE):
        self.paths, self.size = paths, size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        img = Image.open(self.paths[i]).convert("RGB")
        if img.size != (self.size, self.size):  # PIL's resize filters are antialiased
            img = img.resize((self.size, self.size), Image.Resampling.LANCZOS if self.size < img.width else Image.Resampling.BICUBIC)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)  # uint8 CHW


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


def load_meta(vae: str, size: int = IMAGE_SIZE, dataset: str = "afhq_v2") -> dict:
    path = latent_dir(vae, size, dataset) / "meta.json"
    if not path.exists():
        raise SystemExit(f"no cached latents for {vae} at {size} px: run `cli.py prepare --vae {vae} --size {size} --dataset {dataset}` first")
    return json.loads(path.read_text())


def match_by_content(tagger: str, items: pl.DataFrame, paths: list[str], dataset: str = "afhq_v2") -> pl.DataFrame:
    """The tagger saves its own renumbered copies of a Hugging Face folder's images, so its item paths are not ours. Map each item
    (`id`, `value`) to the original image with the same bytes: a DataFrame of `id` and `path`. The mapping is cached next to the latents."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    cache = dataset_root(dataset) / "latents" / f"tagger-{tagger}-paths.parquet"
    if cache.exists():
        mapping = pl.read_parquet(cache)
        if mapping["id"].is_in(items["id"]).all() and len(mapping) >= 0.99 * len(items):
            return mapping
    md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
    with ThreadPoolExecutor(16) as pool:
        by_hash = dict(zip(tqdm(pool.map(md5, paths), total=len(paths), desc="hash images"), paths))
        item_hash = list(tqdm(pool.map(md5, items["value"].to_list()), total=len(items), desc=f"hash {tagger} items"))
    mapping = pl.DataFrame({"id": items["id"], "path": [by_hash.get(h) for h in item_hash]}, schema={"id": pl.Int64, "path": pl.String}).drop_nulls()
    print(f"{tagger}: {len(mapping)} of {len(items)} items matched an image of the dataset by content")
    cache.parent.mkdir(parents=True, exist_ok=True)
    mapping.write_parquet(cache)
    return mapping


def load_tags(tagger: str, paths: list[str], min_count: int, dataset: str = "afhq_v2") -> tuple[np.ndarray, list[str]]:
    """The tagger dataset's tags on these images (matched by resolved path): a (N, V) bool matrix and its tag vocabulary.
    Tags on fewer than `min_count` of the images are left out."""
    d = DATA_ROOT / "tagger" / tagger
    if not (d / "tags.parquet").exists():
        raise SystemExit(f"{d}/tags.parquet not found: tag the dataset in the tagger first (`cli.py serve`)")
    items = pl.read_parquet(d / "items.parquet").select("id", "value")
    items = items.with_columns(pl.col("value").map_elements(os.path.realpath, return_dtype=pl.String).alias("path"))
    if not items["path"].is_in(paths).any():  # the tagger holds its own copies of the images, not our files
        items = match_by_content(tagger, items.select("id", "value"), paths, dataset)
    joined = pl.read_parquet(d / "tags.parquet").join(items.select("id", "path"), on="id").filter(pl.col("path").is_in(paths))
    joined = joined.unique(["path", "tag"])
    counts = joined.group_by("tag").len().filter(pl.col("len") >= min_count)
    vocab = sorted(counts["tag"].to_list())
    if not vocab:
        raise SystemExit(f"no tag in {tagger} is on {min_count}+ of the images")
    row, col = {p: i for i, p in enumerate(paths)}, {t: j for j, t in enumerate(vocab)}
    tags = np.zeros((len(paths), len(vocab)), dtype=bool)
    for path, tag in joined.filter(pl.col("tag").is_in(vocab)).select("path", "tag").iter_rows():
        tags[row[path], col[tag]] = True
    print(f"Tags: {len(vocab)} in the vocabulary; {int(tags.any(1).sum())} of {len(paths)} images carry one, {tags.sum(1).mean():.1f} each")
    return tags, vocab


class Latents(Dataset):
    """Batches of cached latents, indexed by a list of rows (`batch_size=None` in the loader). Training picks the
    original or (with `flip`) the mirrored latent at random per sample; evaluation always the original."""

    def __init__(self, latents: np.ndarray, rows: np.ndarray, labels: np.ndarray, tags: np.ndarray | None, flip: bool, seed: int):
        self.latents, self.rows, self.labels, self.tags, self.flip = latents, rows, labels, tags, flip
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: list[int]):
        i = self.rows[idx]
        flip = self.rng.integers(0, 2, len(i)) if self.flip else np.zeros(len(i), dtype=int)  # which copy: the image's latent or its mirror's
        m = torch.from_numpy(self.latents[i, flip])
        y = torch.from_numpy(self.labels[i]).long()
        t = torch.from_numpy(self.tags[i]).float() if self.tags is not None else torch.zeros(len(i), 0)
        return m, y, t


class SizeBatches:
    """Batch sampler over several resolutions: each epoch shuffles the rows once and gives every batch one resolution, picked at
    random, as indices `size_index * rows + row` (so a batch never mixes shapes, and every image is seen at one size per epoch)."""

    def __init__(self, rows: int, sizes: int, batch_size: int, seed: int):
        self.rows, self.sizes, self.batch_size, self.rng = rows, sizes, batch_size, np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.rows // self.batch_size

    def __iter__(self):
        perm = self.rng.permutation(self.rows)
        for k in range(len(self)):
            s = int(self.rng.integers(self.sizes))
            yield (s * self.rows + perm[k * self.batch_size : (k + 1) * self.batch_size]).tolist()


class MultiSize(Dataset):
    """One `Latents` per resolution behind a single index space (see `SizeBatches`)."""

    def __init__(self, parts: list[Latents]):
        self.parts, self.rows = parts, len(parts[0])

    def __len__(self) -> int:
        return len(self.parts) * self.rows

    def __getitem__(self, idx: list[int]):
        return self.parts[idx[0] // self.rows][[i % self.rows for i in idx]]


class LatentData(L.LightningDataModule):
    """Train / val / test splits of the cached latents at one or several resolutions (`cfg.sizes`, largest first, their caches
    row-aligned). Val is carved from the train split (seeded); test is AFHQv2's own test split. Training batches each have one
    resolution, picked at random; validation and test run once per resolution, in the order of `cfg.sizes`. `mean` and `std`
    (1, C, 1, 1) are the largest resolution's per-channel statistics of the train split's (unmirrored) latents, used for all."""

    def __init__(self, cfg: Config, tags: np.ndarray | None):
        super().__init__()
        self.cfg, self.tags = cfg, tags
        self.mean = self.std = None

    def setup(self, stage: str | None = None) -> None:
        if self.mean is not None:
            return
        cfg = self.cfg
        metas = [load_meta(cfg.vae, size, cfg.dataset) for size in cfg.sizes]
        done = min(m.get("done", m["count"]) for m in metas)  # only the images every resolution has encoded
        index = pl.read_parquet(latent_dir(cfg.vae, cfg.sizes[0], cfg.dataset) / "index.parquet").head(done)
        arrays = []
        for size in cfg.sizes:
            other = pl.read_parquet(latent_dir(cfg.vae, size, cfg.dataset) / "index.parquet").head(done)
            if not other["path"].equals(index["path"]):
                raise SystemExit(f"the {size} px cache is not row-aligned with the {cfg.sizes[0]} px one: re-run prepare --force for one of them")
            arrays.append(np.load(latent_dir(cfg.vae, size, cfg.dataset) / "latents.npy", mmap_mode="r"))  # paged in from disk (reclaimable cache), not copied into RAM
        if cfg.flip and any(a.shape[1] < 2 for a in arrays):
            raise SystemExit("--flip needs caches with mirrors: `prepare --mirror encode --force` (one has none)")
        labels = index["label"].to_numpy()
        train = np.flatnonzero((index["split"] == "train").to_numpy())
        test = np.flatnonzero((index["split"] == "test").to_numpy())
        perm = np.random.default_rng(cfg.seed).permutation(train)
        val_size = min(cfg.val_size, len(train) // 10)  # a small cache keeps most of its images for training
        val, train = np.sort(perm[:val_size]), np.sort(perm[val_size:])
        make = lambda rows, flip: [Latents(a, rows, labels, self.tags, flip, cfg.seed) for a in arrays]
        self.train_ds, self.val_ds, self.test_ds = MultiSize(make(train, cfg.flip)), make(val, False), make(test, False)
        n = s = s2 = 0
        for k in range(0, len(train), 512):
            z = torch.from_numpy(arrays[0][train[k : k + 512], 0]).float()
            n += z.numel() // z.shape[1]
            s, s2 = s + z.sum(dim=(0, 2, 3)), s2 + z.square().sum(dim=(0, 2, 3))
        self.mean = (s / n).view(1, -1, 1, 1)
        self.std = (s2 / n - self.mean.flatten().square()).sqrt().view(1, -1, 1, 1)
        print(f"Latents at {list(cfg.sizes)} px: train {len(train)}, val {len(val)}, test {len(test)}; mean {self.mean.flatten().tolist()}, std {self.std.flatten().tolist()}")

    def _loader(self, ds: Dataset, sampler) -> DataLoader:
        # The arrays are in memory: index whole batches at once instead of collating one sample at a time.
        return DataLoader(ds, batch_size=None, sampler=sampler, pin_memory=torch.cuda.is_available())

    def _eval_loaders(self, parts: list[Latents]) -> DataLoader | list[DataLoader]:
        loaders = [self._loader(p, BatchSampler(SequentialSampler(p), self.cfg.batch_size, drop_last=False)) for p in parts]
        return loaders[0] if len(loaders) == 1 else loaders

    def train_dataloader(self) -> DataLoader:
        ds = self.train_ds
        return self._loader(ds, SizeBatches(ds.rows, len(ds.parts), self.cfg.batch_size, self.cfg.seed))

    def val_dataloader(self) -> DataLoader | list[DataLoader]:
        return self._eval_loaders(self.val_ds)

    def test_dataloader(self) -> DataLoader | list[DataLoader]:
        return self._eval_loaders(self.test_ds)


def pixel_dir(size: int, dataset: str = "afhq_v2") -> Path:
    return dataset_root(dataset) / "pixels" / str(size)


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


class Pixels(Dataset):
    """Rows of the cached uint8 array, indexed a whole batch at a time (a list of rows -> (B, 3, S, S))."""

    def __init__(self, array: np.ndarray, rows: np.ndarray):
        self.array, self.rows = array, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: list[int]) -> torch.Tensor:
        return torch.from_numpy(np.stack([self.array[r] for r in self.rows[sorted(idx)]]))  # a sorted read is friendlier to the page cache; batches are shuffled across, not within


class ImageData(L.LightningDataModule):
    """AFHQv2 pixels for the tokenizer: uint8 batches (B, 3, size, size). The same split as `LatentData`: val is carved from the
    train split (seeded), test is AFHQv2's own test split. Reads the `images` command's cache when it exists (a memory-mapped array,
    no decoding); without one, decodes and resizes the PNGs on the fly in the loader workers (slow)."""

    def __init__(self, cfg: AEConfig):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None) -> None:
        cfg = self.cfg
        index, _ = list_images(dataset_root(cfg.dataset))
        paths = index["path"].to_list()
        cache = pixel_dir(cfg.size, cfg.dataset)
        self.array = None
        if (cache / "meta.json").exists():
            if pl.read_parquet(cache / "index.parquet")["path"].to_list() != paths:
                raise SystemExit(f"{cache} was built from a different set of images: run `images --size {cfg.size} --dataset {cfg.dataset} --force`")
            self.array = np.load(cache / "pixels.npy", mmap_mode="r")
        train = np.flatnonzero((index["split"] == "train").to_numpy())
        test = np.flatnonzero((index["split"] == "test").to_numpy())
        perm = np.random.default_rng(cfg.seed).permutation(train)
        val_size = min(cfg.val_size, len(train) // 10)
        val, train = np.sort(perm[:val_size]), np.sort(perm[val_size:])
        if self.array is not None:
            make = lambda rows: Pixels(self.array, rows)
        else:
            print(f"No pixel cache at {cache}: decoding PNGs every epoch (`images --size {cfg.size} --dataset {cfg.dataset}` builds one)")
            make = lambda rows: Images([paths[i] for i in rows], cfg.size)
        self.train_ds, self.val_ds, self.test_ds = make(train), make(val), make(test)
        print(f"Images at {cfg.size} px ({'cached' if self.array is not None else 'decoded on the fly'}): train {len(train)}, val {len(val)}, test {len(test)}")

    def _loader(self, ds: Dataset, train: bool) -> DataLoader:
        pin = torch.cuda.is_available()
        if self.array is not None:  # batches are built in the dataset: no workers, no per-sample collation
            sampler = BatchSampler(RandomSampler(ds) if train else SequentialSampler(ds), self.cfg.batch_size, drop_last=train)
            return DataLoader(ds, batch_size=None, sampler=sampler, pin_memory=pin)
        w = self.cfg.num_workers
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=train, drop_last=train, num_workers=w, persistent_workers=w > 0, pin_memory=pin)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_ds, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_ds, False)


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
