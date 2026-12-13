"""Structured labels: `facet:value` labels from any labeller (a person, an agent, a model), in one long table.

A tag is a free string, and a list of them mixes levels (`animal` and `dog`), axes (subject, activity, setting) and
spellings. Here each *facet* is one axis of description with a declared kind:

  single  exactly one value, from a closed list
  multi   any number of values: from a closed list, or open (normalised words, `/` for a hierarchy: `animal/dog`)
  text    free text (a description)

`<dataset>/facets.json` declares them: `{"version": 1, "facets": {name: {"kind", "help", "values"?, "open"?}}}`, where
`values` is the closed list (value -> what it means) and a multi facet without it is open. The labels are
`<dataset>/labels.parquet`, one row per (item `id`, `facet`, `value`, `labeller`): a multi facet is several rows, a facet
can be added without touching the rest, and two labellers (you, Haiku, d3) can label the same items and be compared. A
parent in a hierarchy is implied by its children (`animal/dog` is also `animal`; see `with_parents`).

A labeller produces one JSON file per item, `{"id": 12, "labels": {facet: value | [values] | text}}`, and `ingest`
checks every file against the facets, keeps what is legal and reports what is not.
"""

import json
import re
from pathlib import Path

import polars as pl

from store import dataset_dir

KINDS = ("single", "multi", "text")
LABEL_SCHEMA = {"id": pl.Int64, "facet": pl.String, "value": pl.String, "labeller": pl.String}
MAX_VALUES = 8  # per facet and item: more than that is a list, not a label
WORD = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")  # lowercase words, `-` inside a word, `/` for a hierarchy


def facets_path(dataset: str) -> Path:
    return dataset_dir(dataset) / "facets.json"


def labels_path(dataset: str) -> Path:
    return dataset_dir(dataset) / "labels.parquet"


def load_facets(dataset: str) -> dict[str, dict]:
    path = facets_path(dataset)
    if not path.exists():
        raise SystemExit(f"{path} does not exist: declare the facets first")
    return check_facets(json.loads(path.read_text())["facets"])


def check_facets(facets: dict) -> dict[str, dict]:
    if not facets:
        raise SystemExit("no facets declared")
    for name, f in facets.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,29}", name):
            raise SystemExit(f"facet name {name!r}: lowercase letters, digits and _ only")
        if f.get("kind") not in KINDS:
            raise SystemExit(f"facet {name!r}: kind must be one of {KINDS}")
        if f["kind"] == "single" and not f.get("values"):
            raise SystemExit(f"facet {name!r}: a single facet needs its closed list of values")
    return facets


def load_labels(dataset: str) -> pl.DataFrame:
    path = labels_path(dataset)
    return pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=LABEL_SCHEMA)


def normalize(value: object) -> str:
    """`Dog Show` -> `dog-show`, `Animal / Dog` -> `animal/dog`: the spelling every open value is held to."""
    s = re.sub(r"\s*/\s*", "/", str(value).strip().lower())
    return re.sub(r"[^a-z0-9/-]+", "-", s).strip("-/")


def with_parents(value: str) -> list[str]:
    """`animal/dog` -> [`animal`, `animal/dog`]."""
    parts = value.split("/")
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def check_record(facets: dict[str, dict], labels: dict) -> tuple[list[tuple[str, str]], list[str]]:
    """The legal (facet, value) pairs of one item's labels, and what was wrong with the rest."""
    pairs: list[tuple[str, str]] = []
    problems: list[str] = []
    for extra in sorted(set(labels) - set(facets)):
        problems.append(f"{extra}: not a facet")
    for name, f in facets.items():
        if name not in labels or labels[name] in (None, "", []):
            problems.append(f"{name}: missing")
            continue
        raw = labels[name]
        if f["kind"] == "text":
            text = " ".join(str(raw).split())
            pairs.append((name, text))
            continue
        values = [raw] if isinstance(raw, str | int | float) else list(raw)
        if f["kind"] == "single" and len(values) != 1:
            problems.append(f"{name}: needs exactly one value, got {len(values)}")
            continue
        closed = f.get("values")
        kept: list[str] = []
        for v in values:
            v = str(v).strip().lower() if closed else normalize(v)
            if closed and v not in closed:
                problems.append(f"{name}: {v!r} is not one of {sorted(closed)}")
            elif not closed and not WORD.fullmatch(v):
                problems.append(f"{name}: {v!r} is not a normalised word")
            elif v not in kept:
                kept.append(v)
        if len(kept) > MAX_VALUES:
            problems.append(f"{name}: {len(kept)} values, keeping the first {MAX_VALUES}")
            kept = kept[:MAX_VALUES]
        pairs += [(name, v) for v in kept]
    return pairs, problems


def ingest(dataset: str, labeller: str, files: list[Path], n_items: int) -> dict:
    """Merge the labellers' JSON files into `labels.parquet` (an item's earlier labels from this labeller are replaced).
    Returns how many items were read and kept, and the problems found per file."""
    facets = load_facets(dataset)
    rows: list[dict] = []
    problems: dict[str, list[str]] = {}
    seen: set[int] = set()
    for path in sorted(files):
        try:
            rec = json.loads(path.read_text())
            item_id = int(rec["id"])
            labels = rec["labels"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            problems[path.name] = [f"unreadable: {type(e).__name__}: {e}"]
            continue
        if not 0 <= item_id < n_items:
            problems[path.name] = [f"id {item_id} is not an item of the dataset"]
            continue
        if item_id in seen:
            problems[path.name] = [f"id {item_id} appears twice"]
            continue
        seen.add(item_id)
        pairs, bad = check_record(facets, labels)
        if bad:
            problems[path.name] = bad
        rows += [{"id": item_id, "facet": f, "value": v, "labeller": labeller} for f, v in pairs]
    new = pl.DataFrame(rows, schema=LABEL_SCHEMA)
    old = load_labels(dataset)
    mine = pl.col("labeller") == labeller
    old = old.filter(~(mine & pl.col("id").is_in(pl.Series(sorted(seen), dtype=pl.Int64).implode())))
    out = pl.concat([old, new]).sort("labeller", "id", "facet", "value")
    tmp = labels_path(dataset).with_suffix(".tmp")
    out.write_parquet(tmp)
    tmp.replace(labels_path(dataset))
    return {"items": len(seen), "rows": len(new), "problems": problems}


def describe(facets: dict[str, dict]) -> str:
    """The facets as text, for a labeller's instructions."""
    lines = []
    for name, f in facets.items():
        how = {"single": "exactly one value", "multi": "a list of values (may be empty only if truly nothing applies)",
               "text": "free text"}[f["kind"]]  # fmt: skip
        lines.append(f"- {name} ({how}): {f.get('help', '')}")
        if f.get("values"):
            lines += [f"    {v}: {meaning}" for v, meaning in f["values"].items()]
        elif f["kind"] == "multi":
            lines.append("    open: lowercase words, `-` inside a word, `/` for a hierarchy (animal/dog)")
            if f.get("suggested"):
                lines.append(f"    prefer these when they fit: {', '.join(f['suggested'])}")
    return "\n".join(lines)
