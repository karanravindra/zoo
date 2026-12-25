"""The Tagger website's API (FastAPI) and, once `web/` is built, the site itself.

  uv run --group tagger projects/tagger/cli.py serve        then open http://127.0.0.1:8000

The endpoints sit over `store.py`, `probe.py` and `projection.py`; `decide.py` adds the decision models. The server
keeps no selection: the browser holds it and sends item ids. What the server does keep is the tags (saved to
`tags.parquet` on every change), the trained probes and their predictions (memory only: retrain after a restart) and the
one running decision job.
"""

import io
import math
import shutil
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import decide
import embedders
import probe
import projection
import store

WEB_DIST = Path(__file__).parent / "web" / "dist"
MAX_CATEGORIES = 30  # a color-by column keeps its most common values and lumps the rest into "(other)"
SNIPPET = 400  # characters of a text item shown in lists and tooltips
TOUR_DIMS = 8  # principal components a tour turns through
MAX_SUBSET_UMAP = 20000  # a UMAP of part of a dataset is not cached, so it is bounded

api = APIRouter(prefix="/api")


# --- a loaded dataset --------------------------------------------------------------------------------------------------


UNDO_DEPTH = 30


class Dataset:
    """One dataset's items, tags and cached embeddings, reloaded if `embed` rewrites it while the server runs."""

    def __init__(self, name: str):
        self.name = name
        self.dir = store.dataset_dir(name)
        self.mtime = (self.dir / "items.parquet").stat().st_mtime
        self.items = store.load_items(name)
        self.meta = store.load_meta(name)
        self.tags = store.load_tags(name)
        self.n = len(self.items)
        self.lock = threading.RLock()
        self._emb: dict[str, np.ndarray] = {}
        self._xy: dict[tuple, np.ndarray] = {}
        self.pred: dict[str, dict] = {}  # task -> {"label", "conf"} of its latest probe
        self.probes: dict[tuple[str, str], dict] = {}  # (task, embedding) -> probe.train result, plus its "summary"
        self.undo: list[tuple[str, pl.DataFrame]] = []  # (what was done, the tags before it), oldest first; memory only

    def set_tags(self, new: pl.DataFrame, what: str) -> bool:
        """Save a change to the tags, remembering how to undo it (the last `UNDO_DEPTH`). Nothing happens, and False is
        returned, if it changed nothing. Call under `self.lock`."""
        if new.height == self.tags.height and new.sort("id", "tag").equals(self.tags.sort("id", "tag")):  # unique() reorders
            return False
        self.undo = [*self.undo, (what, self.tags)][-UNDO_DEPTH:]
        self.tags = new
        store.save_tags(self.name, new)
        return True

    def X(self, model: str) -> np.ndarray:
        with self.lock:
            if model not in self._emb:
                if model not in store.list_models(self.name):
                    raise HTTPException(404, f"{self.name} has no embedding {model!r}")
                X = store.load_embeddings(self.name, model)
                if len(X) != self.n:
                    raise HTTPException(409, "the embedding and items.parquet differ in length: re-run embed --overwrite")
                self._emb[model] = X
            return self._emb[model]

    def xy(self, model: str, view: str) -> np.ndarray:
        with self.lock:
            if (model, view) not in self._xy:
                X = self.X(model)
                self._xy[model, view] = (
                    projection.umap_2d(self.name, model, X) if view == "umap" else projection.pca(X, 2)
                )
            return self._xy[model, view]

    def tag_strings(self) -> pl.Series:
        """Each item's tags joined into one string ("untagged" if none), by row."""
        joined = self.tags.group_by("id").agg(pl.col("tag").sort().str.join(", ").alias("tag"))
        out = pl.DataFrame({"id": pl.Series(range(self.n), dtype=pl.Int64)}).join(joined, on="id", how="left")
        return out["tag"].fill_null("untagged")

    def facets(self) -> list[str]:
        """The `facet` of every tag written `facet:value`, sorted."""
        names = self.tags["tag"].str.extract(r"^([^:]+):.+$", 1).drop_nulls()
        return sorted(names.unique().to_list())

    def facet_strings(self, facet: str) -> pl.Series:
        """Each item's values of one facet (the `value` of its `facet:value` tags, joined by ", " if it has several), null
        if it has none, by row."""
        mine = self.tags.filter(pl.col("tag").str.starts_with(f"{facet}:")).with_columns(pl.col("tag").str.slice(len(facet) + 1))
        joined = mine.group_by("id").agg(pl.col("tag").sort().str.join(", ").alias("value"))
        return pl.DataFrame({"id": pl.Series(range(self.n), dtype=pl.Int64)}).join(joined, on="id", how="left")["value"]


_datasets: dict[str, Dataset] = {}
_load_lock = threading.Lock()


def get_ds(name: str) -> Dataset:
    if name not in store.list_datasets():  # also keeps `name` from being a path
        raise HTTPException(404, f"no dataset {name!r}")
    with _load_lock:
        ds = _datasets.get(name)
        if ds is None or ds.mtime != (ds.dir / "items.parquet").stat().st_mtime:
            ds = _datasets[name] = Dataset(name)
        return ds


def pick_model(ds: Dataset, model: str) -> str:
    have = store.list_models(ds.name)
    if not have:
        raise HTTPException(404, f"{ds.name} has no embeddings")
    return model if model else have[0]


def check_ids(ds: Dataset, ids: list[int]) -> np.ndarray:
    arr = np.asarray(ids, dtype=np.int64)
    if len(arr) and (arr.min() < 0 or arr.max() >= ds.n):
        raise HTTPException(400, "an item id is out of range")
    return arr


# --- datasets, columns, points -----------------------------------------------------------------------------------------


def decision_columns(ds: Dataset) -> dict[str, tuple[str, str]]:
    """Result column -> (decision, kind) for every decision that has results."""
    out = {}
    for name, d in decide.load_decisions(ds.name).items():
        if decide.results_path(ds.name, name).exists():
            for col, kind in decide.column_kinds(name, d["questions"]).items():
                out[col] = (name, kind)
    return out


def column_list(ds: Dataset) -> list[dict]:
    """What the plots can be colored by."""
    cols = []
    for c, t in ds.items.schema.items():
        if c in ("id", "value"):
            continue
        n_unique = ds.items[c].n_unique()
        if t.is_numeric() or t == pl.Boolean:
            kind = "category" if n_unique <= 12 else "number"
        else:
            kind = "category" if t == pl.String and n_unique <= 50 else None
        if kind:
            cols.append({"key": c, "kind": kind, "group": "data"})
    cols.append({"key": "tag", "kind": "category", "group": "tags"})
    cols += [{"key": f"tag:{facet}", "kind": "category", "group": "tags"} for facet in ds.facets()]  # `species:lion` -> species = lion
    for task in ds.pred:
        cols += [
            {"key": f"prediction:{task}", "kind": "category", "group": "probes"},
            {"key": f"confidence:{task}", "kind": "number", "group": "probes"},
        ]
    cols += [{"key": c, "kind": k, "group": "decisions"} for c, (_, k) in decision_columns(ds).items()]
    return cols


def column_series(ds: Dataset, key: str) -> tuple[pl.Series, str]:
    """(values by row, "category" | "number") of a color-by column."""
    if key == "tag":
        return ds.tag_strings(), "category"
    if key.startswith("tag:"):
        facet = key[4:]
        if facet not in ds.facets():
            raise HTTPException(404, f"no tags of the form {facet}:<value>")
        return ds.facet_strings(facet), "category"
    if key.startswith(("prediction:", "confidence:")):
        what, task = key.split(":", 1)
        p = ds.pred.get(task)
        if p is None:
            raise HTTPException(404, f"no trained probe for {task!r}")
        return (pl.Series(p["label"].tolist(), dtype=pl.String), "category") if what == "prediction" else (
            pl.Series(p["conf"].astype(float)), "number")  # fmt: skip
    dec = decision_columns(ds)
    if key in dec:
        name, kind = dec[key]
        res = decide.load_results(ds.name, name)
        joined = pl.DataFrame({"id": pl.Series(range(ds.n), dtype=pl.Int64)}).join(res.select("id", key), on="id", how="left")
        return joined[key], kind
    if key in ds.items.columns and key not in ("id", "value"):
        for c in column_list(ds):
            if c["key"] == key:
                return ds.items[key], c["kind"]
    raise HTTPException(404, f"no column {key!r}")


def is_nan(v: object) -> bool:
    return isinstance(v, float) and math.isnan(v)


def embeddings(name: str) -> list[str]:
    """The dataset's embeddings, the newest first, so the site opens on the one embedded last."""

    def made(model: str) -> float:
        return (store.dataset_dir(name) / f"emb-{model}.npy").stat().st_mtime

    return sorted(store.list_models(name), key=lambda m: -made(m))


@api.get("/datasets")
def datasets() -> list[dict]:
    out = []
    for name in store.list_datasets():
        meta = store.load_meta(name)
        out.append({"name": name, "modality": meta["modality"], "models": embeddings(name)})
    return out


@api.get("/datasets/{name}")
def dataset(name: str) -> dict:
    ds = get_ds(name)
    return {
        "name": name, "modality": ds.meta["modality"], "n": ds.n, "sources": ds.meta.get("source", []),
        "models": embeddings(name), "text_models": [m for m in embeddings(name) if embedders.has_text_tower(m)], "columns": column_list(ds),
        "item_columns": [c for c in ds.items.columns if c not in ("id", "value")],
    }  # fmt: skip


@api.get("/datasets/{name}/points")
def points(name: str, model: str = "", view: Literal["umap", "pca"] = "umap") -> dict:
    ds = get_ds(name)
    model = pick_model(ds, model)
    xy = ds.xy(model, view)
    return {"model": model, "view": view, "x": np.round(xy[:, 0], 4).tolist(), "y": np.round(xy[:, 1], 4).tolist()}


@api.get("/datasets/{name}/column")
def column(name: str, key: str) -> dict:
    ds = get_ds(name)
    s, kind = column_series(ds, key)
    if kind == "number":
        vals = s.cast(pl.Float64).fill_nan(None)
        return {"key": key, "kind": "number", "values": vals.to_list(), "min": vals.min(), "max": vals.max()}
    s = s.cast(pl.String).fill_null("(missing)")
    counts = s.value_counts(sort=True)
    cats = counts[key if key in counts.columns else counts.columns[0]].to_list()
    if len(cats) > MAX_CATEGORIES:
        cats = [*cats[:MAX_CATEGORIES], "(other)"]
    elif ds.items.schema.get(key, pl.String).is_numeric():  # 3, 4, 5 rather than by how many items have each
        cats = sorted(cats, key=lambda c: float("inf") if c == "(missing)" else float(c))
    codes = s.replace_strict({c: i for i, c in enumerate(cats)}, default=len(cats) - 1, return_dtype=pl.Int64).to_numpy()
    return {
        "key": key, "kind": "category", "categories": cats,
        "counts": np.bincount(codes, minlength=len(cats)).tolist(), "codes": codes.tolist(),
    }  # fmt: skip


# --- items -------------------------------------------------------------------------------------------------------------


class ItemsBody(BaseModel):
    ids: list[int] = Field(max_length=2000)


def item_scores(ds: Dataset, ids: list[int]) -> dict[int, dict]:
    """Per item, its decision columns."""
    out: dict[int, dict] = {}
    for name in decide.load_decisions(ds.name):
        res = decide.load_results(ds.name, name)
        if res is None:
            continue
        for row in res.filter(pl.col("id").is_in(ids)).drop("model").to_dicts():
            out.setdefault(row.pop("id"), {}).update({k: v for k, v in row.items() if not is_nan(v)})
    return out


def item_tags(ds: Dataset, ids: list[int]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for i, tag in ds.tags.filter(pl.col("id").is_in(ids)).sort("tag").select("id", "tag").iter_rows():
        out.setdefault(i, []).append(tag)
    return out


def item_predictions(ds: Dataset, ids: list[int]) -> dict[int, dict]:
    """Per item, what the latest probe of each task says of it."""
    with ds.lock:
        pred = list(ds.pred.items())
    return {i: {task: {"label": str(p["label"][i]), "conf": round(float(p["conf"][i]), 4)} for task, p in pred} for i in ids}


@api.post("/datasets/{name}/items")
def items(name: str, body: ItemsBody) -> list[dict]:
    ds = get_ds(name)
    ids = check_ids(ds, body.ids).tolist()
    rows = ds.items[ids] if ids else ds.items.clear()
    tags, scores, predictions = item_tags(ds, ids), item_scores(ds, ids), item_predictions(ds, ids)
    text = ds.meta["modality"] == "text"
    out = []
    for r in rows.to_dicts():
        i = r["id"]
        out.append({
            "id": i, "source": r.get("source"), "label": r.get("label"), "tags": tags.get(i, []), "scores": scores.get(i, {}),
            "predictions": predictions[i],
            "text": r["value"][:SNIPPET] if text else None, "chars": len(r["value"]) if text else None,
        })  # fmt: skip
    return out


@api.get("/datasets/{name}/item/{item_id}")
def item(name: str, item_id: int) -> dict:
    ds = get_ds(name)
    check_ids(ds, [item_id])
    r = ds.items[item_id].to_dicts()[0]
    value = r.pop("value")
    r.pop("id")
    text = ds.meta["modality"] == "text"
    return {
        "id": item_id, "text": value[:30000] if text else None, "truncated": text and len(value) > 30000,
        "columns": {k: (None if is_nan(v) else v) for k, v in r.items()}, "tags": item_tags(ds, [item_id]).get(item_id, []),
        "scores": item_scores(ds, [item_id]).get(item_id, {}), "predictions": item_predictions(ds, [item_id])[item_id],
    }  # fmt: skip


@lru_cache(maxsize=1024)
def _thumb(path: str, size: int) -> bytes:
    from PIL import Image

    img = Image.open(path)
    img.draft("RGB", (size, size))  # a JPEG is decoded at a reduced size, much faster for a big painting
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


@api.get("/datasets/{name}/image/{item_id}")
def image(name: str, item_id: int, size: int = 192) -> Response:
    ds = get_ds(name)
    if ds.meta["modality"] != "image":
        raise HTTPException(400, "not an image dataset")
    check_ids(ds, [item_id])
    data = _thumb(ds.items["value"][item_id], max(32, min(size, 2048)))
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


# --- tags --------------------------------------------------------------------------------------------------------------


class TagBody(BaseModel):
    ids: list[int]
    tag: str = Field(min_length=1, max_length=80)
    op: Literal["add", "remove"]


def tag_counts(ds: Dataset) -> list[dict]:
    return ds.tags.group_by("tag").len().sort(["len", "tag"], descending=[True, False]).rename({"len": "count"}).to_dicts()


@api.get("/datasets/{name}/tags")
def tags(name: str) -> list[dict]:
    return tag_counts(get_ds(name))


@api.post("/datasets/{name}/tags")
def edit_tags(name: str, body: TagBody) -> list[dict]:
    ds = get_ds(name)
    ids = check_ids(ds, body.ids)
    tag = body.tag.strip()
    if not tag or not len(ids):
        raise HTTPException(400, "give a tag and at least one item")
    sel = pl.DataFrame({"id": ids, "tag": tag}, schema=store.TAG_SCHEMA)
    what = f"Tagged {len(ids):,} items {tag}" if body.op == "add" else f"Removed {tag} from {len(ids):,} items"
    with ds.lock:
        new = pl.concat([ds.tags, sel]).unique() if body.op == "add" else ds.tags.join(sel, on=["id", "tag"], how="anti")
        ds.set_tags(new, what)
        return tag_counts(ds)


@api.get("/datasets/{name}/tags/undo")
def undo_info(name: str) -> dict:
    """What undoing would take back (None if nothing can be undone), and how many steps there are."""
    ds = get_ds(name)
    with ds.lock:
        return {"next": ds.undo[-1][0] if ds.undo else None, "depth": len(ds.undo)}


@api.post("/datasets/{name}/tags/undo")
def undo_tags(name: str) -> dict:
    """Take back the latest change to the tags that is still undoable: adding or removing a tag on items, or accepting
    a probe's predictions. A rename starts the history over (it also changes the probes' tasks)."""
    ds = get_ds(name)
    with ds.lock:
        if not ds.undo:
            raise HTTPException(409, "nothing to undo")
        what, before = ds.undo.pop()
        ds.tags = before
        store.save_tags(name, before)
        return {"tags": tag_counts(ds), "undone": what, "depth": len(ds.undo)}


class RenameBody(BaseModel):
    old: str = Field(min_length=1, max_length=80)  # in the body, not the URL: a tag may hold `/` and `:`
    new: str = Field(min_length=1, max_length=80)
    merge: bool = False  # allow `new` to be a tag that already exists: the two become one


@api.post("/datasets/{name}/tags/rename")
def rename_tag(name: str, body: RenameBody) -> dict:
    """Call a tag something else, everywhere it is used: its items, and the classes of the probes' tasks. Naming it after a
    tag that exists merges the two (an item that had both keeps one), which `merge` must say is meant, since the two
    cannot be told apart again. A probe whose task used the tag is dropped (retrain it): its predictions name the old tag."""
    ds = get_ds(name)
    old, new = body.old, body.new.strip()
    if not new:
        raise HTTPException(400, "give the tag a name")
    if old == new:
        raise HTTPException(400, "that is already its name")
    with ds.lock:
        n_old = int((ds.tags["tag"] == old).sum())
        if n_old == 0:
            raise HTTPException(404, f"no tag {old!r}")
        n_new = int((ds.tags["tag"] == new).sum())
        if n_new and not body.merge:
            raise HTTPException(409, f"{new!r} already tags {n_new} items; renaming {old!r} to it would merge the two")
        renamed = ds.tags.with_columns(pl.when(pl.col("tag") == old).then(pl.lit(new)).otherwise(pl.col("tag")).alias("tag")).unique()
        both = ds.tags.height - renamed.height  # items that had both tags and now have one row
        if n_new:  # the one change that cannot be undone by renaming back
            shutil.copy2(ds.dir / "tags.parquet", ds.dir / "tags.before-merge.parquet")
        store.save_tags(name, renamed)
        ds.tags = renamed
        ds.undo = []  # undoing past a rename would bring back the old name without its tasks
        tasks, changed = probe.rename_class(probe.load_tasks(name), old, new)
        if changed:
            probe.save_tasks(name, tasks)
            for task in changed:
                ds.pred.pop(task, None)
                for key in [k for k in ds.probes if k[0] == task]:
                    del ds.probes[key]
        return {"tags": tag_counts(ds), "renamed": n_old, "merged": both if n_new else 0, "tasks": changed}


@api.get("/datasets/{name}/tags/{tag:path}/ids")  # `:path`: a tag may hold a `/`, which the server decodes from `%2F` before routing
def tagged(name: str, tag: str) -> list[int]:
    return get_ds(name).tags.filter(pl.col("tag") == tag)["id"].sort().to_list()


# --- find similar, zoom ------------------------------------------------------------------------------------------------


class SimilarBody(BaseModel):
    model: str = ""
    ids: list[int]
    k: int = Field(48, ge=1, le=500)


@api.post("/datasets/{name}/similar")
def similar(name: str, body: SimilarBody) -> dict:
    """The items nearest the selection's centroid by cosine similarity (the embeddings are unit-norm)."""
    ds = get_ds(name)
    X = ds.X(pick_model(ds, body.model))
    rows = check_ids(ds, body.ids)
    if not len(rows):
        raise HTTPException(400, "select some items first")
    q = X[rows].mean(axis=0)
    sims = X @ (q / np.linalg.norm(q))
    sims[rows] = -np.inf  # the selection is not its own neighbor
    nn = np.argsort(-sims)[: body.k]
    return {"ids": nn.tolist(), "sims": np.round(sims[nn], 4).tolist()}


_encoders: dict[str, embedders.TextQueryEncoder] = {}  # image-embedding key -> its text tower, loaded on the first query
_encoder_lock = threading.Lock()


def text_encoder(model: str) -> embedders.TextQueryEncoder:
    if not embedders.has_text_tower(model):
        raise HTTPException(400, f"the embedding {model!r} has no text tower, so text search is not possible with it: pick a CLIP, SigLIP or BioCLIP embedding")
    with _encoder_lock:  # also keeps two first queries from loading the same model twice
        if model not in _encoders:
            try:
                _encoders[model] = embedders.TextQueryEncoder(model)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            except Exception as e:  # not downloaded and offline, missing open_clip, ...
                raise HTTPException(503, f"could not load the text tower of {model!r}: {e}") from e
        return _encoders[model]


class SearchBody(BaseModel):
    model: str = ""
    queries: list[str] = Field(min_length=1, max_length=8)  # phrasings of one query: their embeddings are averaged
    k: int = Field(48, ge=1, le=2000)


@api.post("/datasets/{name}/search")
def search(name: str, body: SearchBody) -> dict:
    """The items nearest a text query by cosine similarity, best first: the query's phrasings go through the text tower of
    the embedding being viewed (CLIP-style models share one space for text and images), are averaged and re-normalised."""
    ds = get_ds(name)
    model = pick_model(ds, body.model)
    if ds.meta["modality"] != "image":
        raise HTTPException(400, "text search ranks images: this dataset's items are text")
    queries = [q.strip() for q in body.queries]
    if not all(queries):
        raise HTTPException(400, "a query is empty")
    X = ds.X(model)
    enc = text_encoder(model)
    with _encoder_lock:  # one query at a time: the encoder is not thread-safe and runs on the CPU
        vec = enc.encode(queries)
    if vec.shape[1] != X.shape[1]:
        raise HTTPException(409, f"the text tower gives {vec.shape[1]} dimensions, the embedding has {X.shape[1]}")
    q = vec.mean(axis=0)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise HTTPException(400, "the queries cancel out: use phrasings of the same thing")
    sims = X @ (q / norm).astype(X.dtype)
    k = min(body.k, len(sims))
    top = np.argpartition(-sims, k - 1)[:k] if k < len(sims) else np.arange(len(sims))
    top = top[np.argsort(-sims[top], kind="stable")]
    return {"ids": top.tolist(), "sims": np.round(sims[top].astype(np.float64), 4).tolist(), "model": model, "queries": queries}


class ZoomBody(BaseModel):
    model: str = ""
    ids: list[int]
    method: Literal["umap", "pca", "tour"] = "umap"
    n_neighbors: int = Field(30, ge=2, le=200)  # UMAP: how local the structure it keeps (clamped to the item count)
    min_dist: float = Field(0.1, ge=0, le=0.99)  # UMAP: how tightly points may pack
    seed: int = Field(0, ge=0)


@api.post("/datasets/{name}/zoom")
def zoom(name: str, body: ZoomBody) -> dict:
    """A 2-D layout fit on the given items alone, and the settings used: a UMAP, the first two principal components, or
    for a tour the scores on the top `TOUR_DIMS` of them (`pcs`, one list per component; the page turns through them).
    A UMAP of the whole dataset is cached like the main plot's (so comparing embeddings costs one fit each); one of part
    of it is not: UMAP is single-threaded (seeded), roughly half a minute for 8,000 items."""
    ds = get_ds(name)
    model = pick_model(ds, body.model)
    X = ds.X(model)
    rows = np.unique(check_ids(ds, body.ids))
    everything = len(rows) == ds.n
    if len(rows) < 15:
        raise HTTPException(400, "a layout needs at least 15 items")
    if body.method == "umap" and not everything and len(rows) > MAX_SUBSET_UMAP:
        raise HTTPException(400, f"a UMAP of part of a dataset takes at most {MAX_SUBSET_UMAP:,} items")
    n_neighbors = max(2, min(body.n_neighbors, len(rows) - 1))
    t = time.perf_counter()
    pcs = None
    if body.method == "umap":
        xy = (projection.umap_2d(name, model, X, n_neighbors, body.min_dist, body.seed) if everything
              else projection.umap_fit(X[rows], n_neighbors, body.min_dist, body.seed))  # fmt: skip
    elif body.method == "pca":
        xy = projection.pca(X[rows], 2)
    else:
        dims = min(TOUR_DIMS, X.shape[1]) // 2 * 2  # the tour swaps one screen axis at a time, which closes on an even count
        scores = projection.pca(X[rows], dims)
        xy, pcs = scores[:, :2], np.round(scores.T, 4).tolist()
    return {
        "ids": rows.tolist(), "x": np.round(xy[:, 0], 4).tolist(), "y": np.round(xy[:, 1], 4).tolist(), "pcs": pcs,
        "model": model, "method": body.method, "n_neighbors": n_neighbors if body.method == "umap" else None,
        "min_dist": body.min_dist if body.method == "umap" else None, "seed": body.seed,
        "seconds": round(time.perf_counter() - t, 1),
    }  # fmt: skip


# --- probes ------------------------------------------------------------------------------------------------------------


class TaskBody(BaseModel):
    classes: list[str] = Field(min_length=2)


class TrainBody(BaseModel):
    task: str
    model: str = ""
    C: float = Field(10.0, gt=0)
    balanced: bool = True


class ProbeSelectBody(BaseModel):
    task: str
    model: str = ""
    mode: Literal["uncertain", "class"]
    cls: str = ""
    n: int = Field(48, ge=1, le=2000)
    min_conf: float = 0.9


class AcceptBody(BaseModel):
    task: str
    model: str = ""
    ids: list[int]


@api.get("/datasets/{name}/tasks")
def tasks(name: str) -> dict:
    ds = get_ds(name)
    return {"tasks": probe.load_tasks(name), "trained": sorted(ds.pred)}


@api.get("/datasets/{name}/probes")
def probes(name: str, model: str = "") -> dict:
    """Per task, the labels it has now (`labels`) and, if it was trained on this embedding since the server started, the
    result of that training (`results`)."""
    ds = get_ds(name)
    model = pick_model(ds, model)
    with ds.lock:
        tags, trained = ds.tags, dict(ds.probes)
    labels, results = {}, {}
    for task, classes in probe.load_tasks(name).items():
        y, conflicts = probe.labels(tags, classes, ds.n)
        labels[task] = {"counts": {c: int((y == c).sum()) for c in classes}, "unlabeled": int((y == "").sum()), "conflicts": conflicts}
        if res := trained.get((task, model)):
            results[task] = res["summary"]
    return {"labels": labels, "results": results}


@api.put("/datasets/{name}/tasks/{task}")
def save_task(name: str, task: str, body: TaskBody) -> dict:
    ds = get_ds(name)
    with ds.lock:
        all_tasks = probe.load_tasks(name)
        all_tasks[task] = list(dict.fromkeys(body.classes))
        probe.save_tasks(name, all_tasks)
        for key in [k for k in ds.probes if k[0] == task]:
            del ds.probes[key]
        ds.pred.pop(task, None)
    return all_tasks


@api.delete("/datasets/{name}/tasks/{task}")
def delete_task(name: str, task: str) -> dict:
    ds = get_ds(name)
    with ds.lock:
        all_tasks = probe.load_tasks(name)
        all_tasks.pop(task, None)
        probe.save_tasks(name, all_tasks)
        ds.pred.pop(task, None)
    return all_tasks


def task_classes(ds: Dataset, task: str) -> list[str]:
    classes = probe.load_tasks(ds.name).get(task)
    if not classes:
        raise HTTPException(404, f"no task {task!r}")
    return classes


@api.post("/datasets/{name}/probe/train")
def train(name: str, body: TrainBody) -> dict:
    ds = get_ds(name)
    model = pick_model(ds, body.model)
    X, classes = ds.X(model), task_classes(ds, body.task)
    y, conflicts = probe.labels(ds.tags, classes, ds.n)
    try:
        res = probe.train(X, y, C=body.C, balanced=body.balanced)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    proba = res["proba"]
    label, conf = np.array(res["classes"], dtype=object)[proba.argmax(1)], proba.max(1)
    unl = y == ""
    dist = pl.DataFrame({"predicted": label[unl].tolist()}, schema={"predicted": pl.String}).group_by("predicted").len()
    res["summary"] = {
        "task": body.task, "model": model, "classes": [str(c) for c in res["classes"]],
        "counts": {str(k): int(v) for k, v in res["counts"].items()}, "n": res["n"], "accuracy": res["accuracy"],
        "folds": res.get("folds"), "report": res["report"].to_dicts() if res["report"] is not None else None,
        "conflicts": conflicts, "unlabeled": int(unl.sum()), "mean_confidence_unlabeled": float(conf[unl].mean()) if unl.any() else None,
        "predicted_unlabeled": dist.sort("len", descending=True).rename({"len": "items"}).to_dicts(),
    }  # fmt: skip
    with ds.lock:
        ds.probes[body.task, model] = res
        ds.pred[body.task] = {"label": label, "conf": conf, "model": model}
    return res["summary"]


@api.post("/datasets/{name}/probe/select")
def probe_select(name: str, body: ProbeSelectBody) -> list[int]:
    """Items to label next: the most uncertain unlabeled ones, or the unlabeled ones confidently predicted as a class."""
    ds = get_ds(name)
    model = pick_model(ds, body.model)
    res = ds.probes.get((body.task, model))
    if res is None:
        raise HTTPException(400, "train this task first")
    classes = task_classes(ds, body.task)
    unlabeled = probe.labels(ds.tags, classes, ds.n)[0] == ""
    proba = res["proba"]
    if body.mode == "uncertain":
        return probe.uncertain(proba, unlabeled, body.n).tolist()
    if body.cls not in res["classes"]:
        raise HTTPException(400, f"{body.cls!r} is not a class of {body.task}")
    k = list(res["classes"]).index(body.cls)
    ok = np.flatnonzero(unlabeled & (proba.argmax(1) == k) & (proba.max(1) >= body.min_conf))
    return ok[np.argsort(-proba[ok, k])][: body.n].tolist()


@api.post("/datasets/{name}/probe/accept")
def probe_accept(name: str, body: AcceptBody) -> dict:
    """Tag the selected items the task has no tag for with the probe's predicted class."""
    ds = get_ds(name)
    model = pick_model(ds, body.model)
    res = ds.probes.get((body.task, model))
    if res is None:
        raise HTTPException(400, "train this task first")
    rows = check_ids(ds, body.ids)
    unlabeled = probe.labels(ds.tags, task_classes(ds, body.task), ds.n)[0] == ""
    todo = rows[unlabeled[rows]]
    if not len(todo):
        return {"tagged": 0, "tags": tag_counts(ds)}
    label = np.array(res["classes"], dtype=object)[res["proba"][todo].argmax(1)]
    add = pl.DataFrame({"id": todo, "tag": label.tolist()}, schema=store.TAG_SCHEMA)
    with ds.lock:
        ds.set_tags(pl.concat([ds.tags, add]).unique(), f"Accepted {len(todo):,} predictions of {body.task}")
    return {"tagged": len(todo), "tags": tag_counts(ds)}


# --- decision models ---------------------------------------------------------------------------------------------------


class DecisionBody(BaseModel):
    questions: dict[str, dict]


class RunBody(BaseModel):
    model: str
    max_chars: int = Field(2000, ge=200, le=20000)  # text items: how much of each is sent
    max_side: int = Field(512, ge=128, le=2048)  # image items: the longer side each is shrunk to
    target: Literal["ids", "sample", "all"]
    ids: list[int] = []
    n: int = Field(200, ge=1)
    seed: int = 0
    skip_done: bool = True


class FilterBody(BaseModel):
    column: str
    min: float | None = None
    max: float | None = None
    equals: str | None = None
    among: list[int] | None = None  # restrict to these items (the selection)
    top: int | None = None  # keep this many, the highest values first


class EvaluateBody(BaseModel):
    column: str
    positive: str
    negative: str


@api.get("/ollama/models")
def ollama_models() -> dict:
    return decide.list_models()


def decision_summary(ds: Dataset, name: str, d: dict) -> dict:
    res = decide.load_results(ds.name, name)
    path = decide.results_path(ds.name, name)
    return {
        "name": name, "questions": d["questions"], "n_scored": 0 if res is None else len(res),
        "columns": [{"key": k, "kind": v} for k, v in decide.column_kinds(name, d["questions"]).items()],
        "models": [] if res is None else sorted(res["model"].unique().to_list()),
        "updated": path.stat().st_mtime if res is not None else None,
    }  # fmt: skip


@api.get("/datasets/{name}/decisions")
def decisions(name: str) -> list[dict]:
    ds = get_ds(name)
    return [decision_summary(ds, n, d) for n, d in decide.load_decisions(name).items()]


def refuse_while_running(name: str, decision: str, what: str) -> None:
    job = decide.current_job()
    if job and job.state == "running" and job.dataset == name and job.decision == decision:
        raise HTTPException(409, f"{decision!r} is being run: cancel the run before you {what}")


@api.put("/datasets/{name}/decisions/{decision}")
def save_decision(name: str, decision: str, body: DecisionBody) -> dict:
    ds = get_ds(name)
    try:
        decide.validate_name(decision, "decision name")
        questions = decide.validate_questions(body.questions)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    with ds.lock:
        saved = decide.load_decisions(name)
        res = decide.load_results(name, decision)
        if saved.get(decision, {}).get("questions") != questions:
            refuse_while_running(name, decision, "change its questions")
        if res is not None and saved.get(decision, {}).get("questions") != questions:
            raise HTTPException(409, f"{len(res):,} items are already scored with the current questions: clear them first, or save under a new name")
        saved[decision] = {"questions": questions}
        decide.save_decisions(name, saved)
    return decision_summary(ds, decision, saved[decision])


@api.delete("/datasets/{name}/decisions/{decision}")
def delete_decision(name: str, decision: str) -> dict:
    ds = get_ds(name)
    refuse_while_running(name, decision, "delete it")
    with ds.lock:
        saved = decide.load_decisions(name)
        saved.pop(decision, None)
        decide.save_decisions(name, saved)
        decide.clear_results(name, decision)
    return {"ok": True}


@api.delete("/datasets/{name}/decisions/{decision}/results")
def clear_decision_results(name: str, decision: str) -> dict:
    get_ds(name)
    refuse_while_running(name, decision, "clear its results")
    decide.clear_results(name, decision)
    return {"ok": True}


@api.post("/datasets/{name}/decisions/{decision}/run")
def run_decision(name: str, decision: str, body: RunBody) -> dict:
    ds = get_ds(name)
    modality = ds.meta["modality"]
    saved = decide.load_decisions(name).get(decision)
    if saved is None:
        raise HTTPException(404, f"no decision {decision!r}")
    models = decide.list_models()
    if not models["available"]:
        raise HTTPException(503, f"cannot reach Ollama at {models['host']}: {models['error']}")
    model = next((m for m in models["models"] if m["name"] == body.model and m["decision"]), None)
    if model is None:
        raise HTTPException(400, f"{body.model!r} is not a local model with the decision capability (ollama pull it)")
    if modality == "image" and not model.get("vision"):
        raise HTTPException(400, f"{body.model!r} cannot read images (it lacks the vision capability); pick one that can")

    ids = np.unique(check_ids(ds, body.ids)) if body.target == "ids" else np.arange(ds.n)
    if body.skip_done and (res := decide.load_results(name, decision)) is not None:
        ids = ids[~np.isin(ids, res["id"].to_numpy())]
    if body.target == "sample" and len(ids) > body.n:  # drawn from what is left, so a second sample adds new items
        ids = np.sort(np.random.default_rng(body.seed).choice(ids, body.n, replace=False))
    if not len(ids):
        raise HTTPException(400, "nothing to run: every one of those items is already scored (or none were chosen)")
    values = ds.items["value"].gather(ids.tolist()).to_list()  # the texts, or the image paths
    try:
        job = decide.start_job(name, decision, saved["questions"], body.model, ids.tolist(), values, body.max_chars, modality, body.max_side)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return job.public()


@api.get("/jobs/current")
def current_job() -> dict | None:
    job = decide.current_job()
    return job.public() if job else None


@api.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = decide.current_job()
    if job is None or job.id != job_id:
        raise HTTPException(404, "no such run")
    job.cancel.set()
    return job.public()


@api.get("/datasets/{name}/decisions/{decision}/summary")
def decision_stats(name: str, decision: str) -> list[dict]:
    """Per result column, the distribution of what the model said."""
    get_ds(name)
    saved = decide.load_decisions(name).get(decision)
    res = decide.load_results(name, decision)
    if saved is None or res is None:
        return []
    out = []
    for q, spec in saved["questions"].items():
        col = f"{decision}.{q}"
        if col not in res.columns:
            continue
        s = res[col].drop_nulls()
        if spec["type"] == "choice":
            vc = s.value_counts(sort=True)
            out.append({"key": col, "question": q, "type": "choice", "bars": [{"label": r[col], "count": r["count"]} for r in vc.to_dicts()]})
            continue
        lo, hi = (0.0, 1.0) if spec["type"] == "noul" else (0.0, float(len(spec["criteria"]) - 1))
        counts, edges = np.histogram(s.to_numpy(), bins=20, range=(lo, hi))
        out.append({
            "key": col, "question": q, "type": spec["type"], "mean": float(s.mean()) if len(s) else None,
            "bars": [{"label": f"{edges[i]:.2f}", "count": int(c)} for i, c in enumerate(counts)], "range": [lo, hi],
        })  # fmt: skip
    return out


@api.post("/datasets/{name}/decisions/select")
def decision_select(name: str, body: FilterBody) -> dict:
    """Item ids whose decision column passes a filter, to select in the plots."""
    ds = get_ds(name)
    s, kind = column_series(ds, body.column)
    if body.column not in decision_columns(ds):
        raise HTTPException(400, "filter a decision column")
    mask = s.is_not_null()
    if body.equals is not None:
        mask &= s.cast(pl.String) == body.equals
    if body.min is not None:
        mask &= s >= body.min
    if body.max is not None:
        mask &= s <= body.max
    if body.among is not None:
        among = np.zeros(ds.n, dtype=bool)
        among[check_ids(ds, body.among)] = True
        mask &= pl.Series(among)
    ids = np.flatnonzero(mask.fill_null(False).to_numpy())
    total = len(ids)
    if body.top is not None and kind == "number":
        vals = s.cast(pl.Float64).to_numpy()
        ids = ids[np.argsort(-vals[ids])][: body.top]
    return {"ids": ids.tolist(), "total": total}


@api.post("/datasets/{name}/decisions/evaluate")
def decision_evaluate(name: str, body: EvaluateBody) -> dict:
    """How well a numeric decision column agrees with two of your tags (positive vs negative), at a sweep of thresholds."""
    from sklearn.metrics import roc_auc_score

    ds = get_ds(name)
    s, kind = column_series(ds, body.column)
    if kind != "number" or body.column not in decision_columns(ds):
        raise HTTPException(400, "evaluate a yes/no or score column")
    pos = set(ds.tags.filter(pl.col("tag") == body.positive)["id"].to_list())
    neg = set(ds.tags.filter(pl.col("tag") == body.negative)["id"].to_list())
    v = s.cast(pl.Float64).to_numpy()
    rows = np.array(sorted(pos ^ neg), dtype=np.int64)  # an item with both tags is a conflict
    rows = rows[~np.isnan(v[rows])] if len(rows) else rows
    y = np.array([i in pos for i in rows], dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        raise HTTPException(400, "need scored items with the positive tag and scored items with the negative tag")
    v = v[rows]
    curve = []
    for t in np.unique(np.quantile(v, np.linspace(0, 1, 21))):
        pred = v >= t
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        curve.append({"threshold": float(t), "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
                      "accuracy": float((pred == (y == 1)).mean())})  # fmt: skip
    return {"column": body.column, "positives": int(y.sum()), "negatives": int(len(y) - y.sum()), "auc": float(roc_auc_score(y, v)), "curve": curve}


# --- app ---------------------------------------------------------------------------------------------------------------

app = FastAPI(title="Tagger")
app.include_router(api)

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404, "no such endpoint")
        file = (WEB_DIST / path).resolve()
        if path and file.is_file() and WEB_DIST.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(WEB_DIST / "index.html")
