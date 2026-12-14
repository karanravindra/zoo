"""Benchmark pages, shared by `bench.py` (HF) and `vllm_bench.py` (vLLM, which runs in its own env): no zoo imports here."""

from __future__ import annotations

import io
import json
from pathlib import Path

from datasets import load_dataset
from PIL import Image

PROMPT_V1 = "Convert this page to docling."  # granite-docling-258M: DocTags, free-form prompts
PROMPT_V2 = "<doclang>"  # granite-docling-v2: DocLang, only `<doclang>` and bracketed task prompts


def is_v2(target: str) -> bool:
    """The v2 family (500M, 2B): `granite_docling` model type, DocLang output, a density router that picks the image route."""
    return "docling-v2" in target.lower()


def page_prompt(target: str, prompt: str = "") -> str:
    """The prompt pages are run with: `prompt` if given (a task prompt, e.g. `<doclang> [<ocr>]`), else the target's page prompt."""
    return prompt or (PROMPT_V2 if is_v2(target) else PROMPT_V1)


# task -> (HF dataset, split, v1 prompt, v2 prompt). `val` reads the pages `prepare` wrote instead. The v2 model takes only
# `<doclang>` plus bracketed tasks (model card); the chart prompt is a guess, as the card lists no chart task.
OOD = {
    "chart": ("docling-project/SynthChartNet", "train", "Convert chart to table.", "<doclang> [<picture>]"),
    "formula": ("docling-project/SynthFormulaNet", "test", "Convert formula to LaTeX.", "<doclang> [<formula>]"),
    "code": ("docling-project/SynthCodeNet", "test", "Convert code to text.", "<doclang> [<code>]"),
}


def save_shard(out: Path, index: int, rows: list[dict]) -> str:
    """Write one parquet shard of {image, tokens, finish, fine} rows; returns its file name."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    name = f"shard_{index:04d}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), out / name)
    return name


def write_manifest(out: Path, cfg: dict, done: int, shards: list[str]) -> None:
    settings = {key: value for key, value in cfg.items() if key != "out"}
    (out / "manifest.json").write_text(json.dumps({"settings": settings, "num_pages": done, "shards": shards}, indent=2))


def distill_shards(data: str, *, target: str | None = None, prompt: str = "") -> list[str]:
    """Read one committed build. Older distillation directories used a flat shard layout."""
    root = Path(data)
    pointer = root / "current"
    if pointer.is_symlink():
        root = pointer.resolve(strict=True)
    manifest = root / "manifest.json"
    if manifest.is_file():
        build = json.loads(manifest.read_text())
        if target is not None and (build["settings"]["target"] != target or build["settings"]["prompt"] != page_prompt(target, prompt)):
            raise ValueError(f"{root}: stored responses were generated with a different target or prompt")
        files = [root / name for name in build["shards"]]
    else:
        files = sorted(root.glob("shard_*.parquet"))
    if not files or not all(path.is_file() for path in files):
        raise FileNotFoundError(f"missing distillation shards in {root}; run `cli.py prepare`")
    return [str(path) for path in files]


def load_pages(task: str, data: str, n_pages: int, target: str, prompt: str = "") -> tuple[list[Image.Image], str]:
    """(n_pages images, the target's prompt for the task). `val` = the first pages of the prepared shards, which training held out."""
    if task == "val":
        files = distill_shards(data)
        ds = load_dataset("parquet", data_files=files, split="train")
        return [Image.open(io.BytesIO(ds[i]["image"])).convert("RGB") for i in range(n_pages)], page_prompt(target, prompt)
    name, split, v1, v2 = OOD[task]
    stream = load_dataset(name, split=split, streaming=True).shuffle(seed=0, buffer_size=500)
    return [ex["images"][0].convert("RGB") for ex in stream.take(n_pages)], v2 if is_v2(target) else v1
