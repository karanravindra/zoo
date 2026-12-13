"""Turn a source (image folder, table file, Hugging Face dataset) into the items table: `id`, `value`, extra columns."""

import io
import json
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image as PILImage

from config import EmbedConfig

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
SCALARS = (pl.String, pl.Boolean, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
           pl.Float32, pl.Float64)  # fmt: skip
TABLES = {".jsonl": pl.read_ndjson, ".ndjson": pl.read_ndjson, ".json": pl.read_json, ".csv": pl.read_csv,
          ".parquet": pl.read_parquet}  # fmt: skip


def load_source(cfg: EmbedConfig, out_dir: Path) -> pl.DataFrame:
    """The items of every source, stacked: `id` (0..N-1), `value` (an image path or the text), `source` (which source it
    came from) and the sources' other scalar columns (null where a source lacks one). A folder's sub-folder names
    become a `label` column; images of a Hugging Face dataset are saved under `out_dir/images/<source>/`."""
    names = [_source_name(s) for s in cfg.source]
    if len(set(names)) != len(names):
        raise SystemExit(f"sources need distinct names, got {names}")
    parts = _keep_clashing_columns_apart([_load_one(src, name, cfg, out_dir) for src, name in zip(cfg.source, names)], names)
    df = pl.concat(parts, how="diagonal_relaxed")
    return df.with_row_index("id").with_columns(pl.col("id").cast(pl.Int64))


def _keep_clashing_columns_apart(parts: list[pl.DataFrame], names: list[str]) -> list[pl.DataFrame]:
    """A column that sources hold as different kinds of value (FairFace's `age` is a bucket such as "20-29", UTKFace's an
    integer) would be cast to one string column of both, so each source keeps its own as `<source>_<column>`. Columns of
    one kind (`gender`, or integers of different widths) still merge, and a column that is empty in a source does not clash."""

    def kind(dtype: pl.DataType) -> str:
        return "number" if dtype.is_numeric() else str(dtype)

    kinds: dict[str, set[str]] = {}
    for part in parts:
        for col, dtype in part.schema.items():
            if dtype != pl.Null:
                kinds.setdefault(col, set()).add(kind(dtype))
    clash = {col for col, k in kinds.items() if len(k) > 1}
    return [part.rename({c: f"{name}_{c}" for c in part.columns if c in clash}) for part, name in zip(parts, names)]


def _source_name(source: str) -> str:
    """`/data/celeba_hq` -> `celeba_hq`, `merkol/ffhq-256` -> `ffhq-256`."""
    return Path(source).name or source


def _load_one(source: str, name: str, cfg: EmbedConfig, out_dir: Path) -> pl.DataFrame:
    src = Path(source).expanduser()
    col = cfg.column or cfg.modality
    if src.is_dir() and not any(src.rglob("*.parquet")):
        if cfg.modality != "image":
            raise SystemExit(f"{source} is a folder of images; use a table file or dataset id for text")
        files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        df = pl.DataFrame({"value": [str(p.resolve()) for p in files]}, schema={"value": pl.String})
        labels = [p.parent.relative_to(src).as_posix() for p in files]
        if any(labels):
            df = df.with_columns(label=pl.Series(labels, dtype=pl.String))
    elif src.suffix.lower() in TABLES:
        table = TABLES[src.suffix.lower()](src)
        if cfg.limit and cfg.limit < len(table):
            table = table[_sample(len(table), cfg)]
        df = _with_value(table, col, cfg.turns)
    else:  # a Hugging Face dataset id, or a local folder of parquet files
        df = _load_hf(source, cfg, col, out_dir / "images" / name)
    if cfg.limit and cfg.limit < len(df):
        df = df[_sample(len(df), cfg)]
    if not len(df):
        raise SystemExit(f"no items found in {source}")
    return df.rename({"source": "source_orig"} if "source" in df.columns else {}).with_columns(source=pl.lit(name))


def _sample(n: int, cfg: EmbedConfig) -> np.ndarray:
    """`cfg.limit` of `n` row indices, at random (a source is sorted by folder, so its head is one class) but in order."""
    return np.sort(np.random.default_rng(cfg.seed).choice(n, cfg.limit, replace=False))


def _with_value(df: pl.DataFrame, col: str, turns: str = "all") -> pl.DataFrame:
    if col not in df.columns:
        raise SystemExit(f"no column {col!r}; the source has {df.columns} (set --column)")
    extras = [c for c, t in df.schema.items() if c != col and isinstance(t, SCALARS)]
    # An extra column named like one of ours would clash.
    extras = [pl.col(c).alias(f"{c}_orig" if c in ("id", "value") else c) for c in extras]
    if is_chat(df.schema[col]):
        value = pl.lit(pl.Series([render_chat(m, turns) for m in df[col].to_list()], dtype=pl.String))
    else:
        value = pl.col(col).cast(pl.String).fill_null("")
    return df.select(value.alias("value"), *extras)


def is_chat(dtype: pl.DataType) -> bool:
    """A list of messages: structs with a `role` and a `content`."""
    if not (isinstance(dtype, pl.List) and isinstance(dtype.inner, pl.Struct)):
        return False
    return {"role", "content"} <= {f.name for f in dtype.inner.fields}


def render_chat(messages: list[dict] | None, turns: str) -> str:
    """One text per conversation: the first user message (`first`), or every message as `role: content` (`all`)."""
    msgs = [(m["role"] or "", m["content"] or "") for m in messages or []]
    if turns == "first":
        return next((content for role, content in msgs if role == "user"), "")
    return "\n\n".join(f"{role}: {content}" for role, content in msgs)


def _load_hf(source: str, cfg: EmbedConfig, col: str, img_dir: Path) -> pl.DataFrame:
    from datasets import Image, concatenate_datasets, load_dataset

    if cfg.split == "all":  # train, validation and test, one after the other
        ds = concatenate_datasets(list(load_dataset(source).values()))
    else:
        ds = load_dataset(source, split=cfg.split)
    rows = _sample(len(ds), cfg) if cfg.limit and cfg.limit < len(ds) else np.arange(len(ds))
    ds = ds.select(rows)
    if col not in ds.column_names:
        raise SystemExit(f"no column {col!r}; the dataset has {ds.column_names} (set --column)")
    sidecar = Path(source).expanduser() / "labels.json"  # names for integer columns of a local folder of shards
    extra = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    if cfg.modality == "text":
        return _with_value(_named_labels(ds.to_polars(), ds.features, extra), col, cfg.turns)
    img_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    # One row at a time (ds[col] would decode the whole column), named by the row's index in the full dataset.
    for i, row in zip(rows, ds.select_columns([col]).cast_column(col, Image(decode=False))):
        paths.append(str(_save_image(row[col], img_dir / f"{i:07d}")))
    df = pl.DataFrame({col: paths}, schema={col: pl.String})
    rest = ds.remove_columns(col)
    if rest.column_names:  # FFHQ has no other column, and an empty table cannot be joined to
        df = pl.concat([df, _named_labels(rest.to_polars(), rest.features, extra)], how="horizontal")
    return _with_value(df, col)


def _named_labels(df: pl.DataFrame, features: dict, extra: dict[str, list[str]]) -> pl.DataFrame:
    """A class-label column holds integers (-1 = none); show its names instead, so a legend reads "Impressionism".
    The names come from the dataset's features, or from `extra` (a folder's `labels.json`: column -> list of names),
    since a folder of parquet shards does not carry them."""
    from datasets import ClassLabel

    names = {c: f.names for c, f in features.items() if isinstance(f, ClassLabel)} | extra
    names = {c: dict(enumerate(n)) for c, n in names.items() if c in df.columns}
    return df.with_columns(pl.col(c).replace_strict(m, default=None, return_dtype=pl.String) for c, m in names.items())


def _save_image(image: dict, stem: Path) -> Path:
    """Write a dataset image to `<stem>.jpg`/`.png`: a JPEG or PNG keeps its bytes (re-encoding a large painting costs
    seconds and several times the disk), anything else is converted to PNG."""
    for ext in (".jpg", ".png"):  # already saved by an earlier run
        if stem.with_suffix(ext).exists():
            return stem.with_suffix(ext)
    data = image["bytes"] or Path(image["path"]).read_bytes()
    img = PILImage.open(io.BytesIO(data))
    ext = {"JPEG": ".jpg", "PNG": ".png"}.get(img.format or "")
    path = stem.with_suffix(ext or ".png")
    if ext:
        path.write_bytes(data)
    else:
        img.convert("RGB").save(path)
    return path
