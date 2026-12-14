"""Tagger: embed a dataset, look at it, tag it.

  uv run projects/tagger/cli.py embed --name faces --source /path/to/images [more sources...] [flags]
  uv run projects/tagger/cli.py embed --name reviews --modality text --source reviews.jsonl
  uv run projects/tagger/cli.py project --name faces                      precompute the UMAP the site shows
  uv run --group tagger projects/tagger/cli.py serve                      the website: explore, tag, probe, run decision models
  uv run marimo edit projects/tagger/app.py                               the older notebook version of the explorer

`<command> --help` lists a command's flags. Files go to `<DATA_ROOT>/tagger/<name>/` (see store.py).
"""

import json
import shutil
from typing import Annotated

import numpy as np
import polars as pl
import tyro

from config import EmbedConfig, ProjectConfig, ServeConfig
from data import load_source
from embedders import make_embedder, resolve
from projection import umap_2d
from store import dataset_dir, load_embeddings, resolve_model, slug


def embed(cfg: EmbedConfig) -> None:
    out = dataset_dir(cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    key = slug(resolve(cfg.modality, cfg.model)[0])
    emb_path = out / f"emb-{key}.npy"
    caption_path = out / f"emb-{key}-caption.npy"
    if cfg.caption and cfg.modality != "image":
        raise SystemExit("--caption describes images; a text dataset is already its own text")
    wanted = [p for p in (emb_path, caption_path if cfg.caption else None) if p and (cfg.overwrite or not p.exists())]
    if not wanted:
        print(f"{emb_path} exists (--overwrite to recompute)")
        return

    items_path = out / "items.parquet"
    items = load_source(cfg, out)
    if items_path.exists() and not cfg.overwrite:
        # A second model for the same dataset must line up row for row with the first.
        have = pl.read_parquet(items_path)
        if have["value"].to_list() != items["value"].to_list():
            raise SystemExit(f"{list(cfg.source)} no longer matches {items_path} (--overwrite to replace the dataset)")
    else:
        items.write_parquet(items_path)
        (out / "meta.json").write_text(
            json.dumps({"modality": cfg.modality, "source": list(cfg.source), "column": cfg.column}, indent=2)
        )
        # Tags, probe tasks' labels and decision results all refer to item ids, which just changed.
        (out / "tags.parquet").unlink(missing_ok=True)
        shutil.rmtree(out / "decisions", ignore_errors=True)
    print(f"{len(items):,} items")

    if emb_path in wanted:
        _, embedder = make_embedder(cfg.modality, cfg.model)
        X = embedder.embed(items["value"].to_list(), batch_size=cfg.batch_size, num_workers=cfg.num_workers)
        np.save(emb_path, X)
        print(f"wrote {emb_path} {X.shape}")
    if caption_path in wanted:
        missing = [c for c in cfg.caption if c not in items.columns]
        if missing:
            raise SystemExit(f"no caption column {missing}; the items have {items.columns}")
        # One text per image: its captions, a line each (the five of Flickr8k say the same thing in different words).
        joined = pl.concat_str([pl.col(c).fill_null("") for c in cfg.caption], separator="\n")
        texts = items.select(joined.alias("caption"))["caption"].to_list()
        _, text_embedder = make_embedder("text", cfg.caption_model)
        T = text_embedder.embed(texts, batch_size=cfg.batch_size, num_workers=0)
        fused = with_captions(np.load(emb_path), T, cfg.caption_weight)
        np.save(caption_path, fused)
        print(f"wrote {caption_path} {fused.shape}")


def with_captions(X: np.ndarray, T: np.ndarray, weight: float) -> np.ndarray:
    """The image vectors and the caption vectors side by side, scaled so that a row has unit length and the dot product of
    two rows is (1 - weight) x how alike the pictures look + weight x how alike the captions read. Two different
    embedding spaces are not averaged (that would mix their axes); each keeps its own."""
    if not 0 <= weight <= 1:
        raise SystemExit(f"--caption-weight is a share between 0 and 1, got {weight}")
    return np.concatenate([np.sqrt(1 - weight) * X, np.sqrt(weight) * T], axis=1).astype(np.float32)


def project(cfg: ProjectConfig) -> None:
    model = resolve_model(cfg.name, cfg.model)
    X = load_embeddings(cfg.name, model)
    xy = umap_2d(cfg.name, model, X, cfg.n_neighbors, cfg.min_dist, cfg.seed, cfg.overwrite)
    print(f"{cfg.name}/{model}: UMAP {xy.shape}")


def serve(cfg: ServeConfig) -> None:
    import uvicorn

    from server import app  # imported here so `embed` and `project` do not need the website's dependencies

    uvicorn.run(app, host=cfg.host, port=cfg.port)


Command = (
    Annotated[EmbedConfig, tyro.conf.subcommand("embed")]
    | Annotated[ProjectConfig, tyro.conf.subcommand("project")]
    | Annotated[ServeConfig, tyro.conf.subcommand("serve")]
)


def main(cmd: Command) -> None:
    match cmd:
        case EmbedConfig():
            embed(cmd)
        case ProjectConfig():
            project(cmd)
        case ServeConfig():
            serve(cmd)


if __name__ == "__main__":
    main(tyro.cli(Command, description=__doc__))
