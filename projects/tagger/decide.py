"""Decision models: a local Ollama model scores typed questions about each item, with no free-form generation.

A *decision* is a named set of questions saved in `<dataset>/decisions.json`. Each question is one of

  noul    yes/no: the answer is the probability that it is true
  choice  one of several named options: the answer is the chosen option and its confidence
  score   a rating on an ordered rubric: the answer is the probability-weighted level (0 = first level)

Running a decision over items writes `<dataset>/decisions/<decision>.parquet`: `id`, `model`, and one column per question
named `<decision>.<question>` (a choice also gets `<decision>.<question>.conf`). The columns join to the items by id, so
the site can color, filter and tag by them.

The model is called through Ollama's `/v1/systemone` endpoint (`ollama pull d3`). Each question costs a full forward pass
over the item (measured: about 0.9 s per question for 1,500 characters of d3 on an M-series Mac), and parallel requests
do not help, so a run is one worker thread that saves its results every few items and can be cancelled.

An image dataset works too, with a model that has the `vision` capability: each image is sent (shrunk to a JPEG) beside
a fixed neutral `state`. The item's own columns (style, label, ...) are never sent, so they cannot leak into the answers.
"""

import base64
import io
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

import httpx
import polars as pl
from PIL import Image

from store import dataset_dir

QUESTION_TYPES = ("noul", "choice", "score")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,39}")
SAVE_EVERY = 20  # items between writes of the results file
IMAGE_STATE = "An image to judge."  # `state` is required even for an image; the questions carry the context


def ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    return host if host.startswith("http") else f"http://{host}"


# --- questions and their saved sets -----------------------------------------------------------------------------------


def validate_name(name: str, what: str) -> str:
    if not NAME.fullmatch(name):
        raise ValueError(f"{what} {name!r} must be letters, digits, '_' or '-', start with a letter, 40 characters at most")
    return name


def validate_questions(questions: dict) -> dict:
    """The questions in the shape Ollama takes, or a ValueError saying what is wrong."""
    if not questions:
        raise ValueError("a decision needs at least one question")
    out = {}
    for name, q in questions.items():
        validate_name(name, "question name")
        kind, instructions = q.get("type"), str(q.get("instructions", "")).strip()
        if kind not in QUESTION_TYPES:
            raise ValueError(f"{name}: type must be one of {QUESTION_TYPES}")
        if not instructions:
            raise ValueError(f"{name}: write the question")
        criteria = q.get("criteria")
        if kind == "noul":
            criteria = criteria or {}
            if not isinstance(criteria, dict) or not set(criteria) <= {"true", "false"}:
                raise ValueError(f"{name}: a yes/no question's criteria may only describe 'true' and 'false'")
            criteria = {k: str(v).strip() for k, v in criteria.items() if str(v).strip()}
        elif kind == "choice":
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise ValueError(f"{name}: a choice needs at least two options")
            criteria = {str(k).strip(): str(v).strip() for k, v in criteria.items()}
            if any(not k or not v for k, v in criteria.items()):
                raise ValueError(f"{name}: every option needs a name and a description")
        else:
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise ValueError(f"{name}: a score needs at least two levels")
            criteria = [str(v).strip() for v in criteria]
            if any(not v for v in criteria):
                raise ValueError(f"{name}: every level needs a description")
        out[name] = {"type": kind, "instructions": instructions, "criteria": criteria}
    return out


def load_decisions(dataset: str) -> dict[str, dict]:
    path = dataset_dir(dataset) / "decisions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save_decisions(dataset: str, decisions: dict[str, dict]) -> None:
    path = dataset_dir(dataset) / "decisions.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(decisions, indent=2))
    os.replace(tmp, path)


def column_kinds(decision: str, questions: dict) -> dict[str, str]:
    """Result column -> "number" or "category", for every column a decision writes."""
    kinds = {}
    for name, q in questions.items():
        col = f"{decision}.{name}"
        kinds[col] = "category" if q["type"] == "choice" else "number"
        if q["type"] == "choice":
            kinds[f"{col}.conf"] = "number"
    return kinds


# --- results ----------------------------------------------------------------------------------------------------------


def results_path(dataset: str, decision: str):
    return dataset_dir(dataset) / "decisions" / f"{decision}.parquet"


def load_results(dataset: str, decision: str) -> pl.DataFrame | None:
    path = results_path(dataset, decision)
    return pl.read_parquet(path) if path.exists() else None


def clear_results(dataset: str, decision: str) -> None:
    results_path(dataset, decision).unlink(missing_ok=True)


def merge_results(dataset: str, decision: str, rows: list[dict]) -> None:
    """Add `rows` to the results file (new rows win for an id), atomically."""
    if not rows:
        return
    path = results_path(dataset, decision)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pl.DataFrame(rows).with_columns(pl.col("id").cast(pl.Int64))
    old = load_results(dataset, decision)
    if old is not None:
        old = old.filter(~pl.col("id").is_in(new["id"].implode()))
        new = pl.concat([old, new], how="diagonal_relaxed")
    tmp = path.with_suffix(".tmp")
    new.sort("id").write_parquet(tmp)
    os.replace(tmp, path)


def flatten(decision: str, questions: dict, answers: dict, model: str, item_id: int) -> dict:
    row: dict = {"id": item_id, "model": model}
    for name, q in questions.items():
        col, a = f"{decision}.{name}", answers[name]
        if q["type"] == "noul":
            row[col] = float(a["noul"])
        elif q["type"] == "choice":
            row[col] = str(a["choice"])
            row[f"{col}.conf"] = float(a.get("confidence", float("nan")))
        else:
            row[col] = float(a["score"])
    return row


# --- Ollama -----------------------------------------------------------------------------------------------------------

_models_cache: tuple[float, dict] | None = None


def list_models() -> dict:
    """The local Ollama models, each flagged with whether it has the `decision` and the `vision` capability."""
    global _models_cache
    if _models_cache and time.time() - _models_cache[0] < 20:
        return _models_cache[1]
    try:
        with httpx.Client(base_url=ollama_host(), timeout=10) as c:
            found = c.get("/api/tags").raise_for_status().json()["models"]
            models = []
            for m in found:
                caps = c.post("/api/show", json={"model": m["name"]}).json().get("capabilities", [])
                models.append({"name": m["name"], "size": m["size"], "decision": "decision" in caps, "vision": "vision" in caps})
        out = {"available": True, "host": ollama_host(), "models": sorted(models, key=lambda m: (not m["decision"], m["name"]))}
    except (httpx.HTTPError, KeyError, ValueError) as e:
        out = {"available": False, "host": ollama_host(), "error": str(e) or type(e).__name__, "models": []}
    _models_cache = (time.time(), out)
    return out


def encode_image(path: str, side: int) -> str:
    """The image as base64 JPEG (Ollama takes PNG, JPEG or WebP) with its longer side at most `side` pixels: a painting
    is several megapixels, and the model reads far fewer."""
    with Image.open(path) as im:
        im.draft("RGB", (side, side))  # a JPEG is decoded at a reduced size, which is much faster
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def ask(client: httpx.Client, model: str, state: str, questions: dict, images: list[str] | None = None) -> dict:
    body: dict = {"model": model, "state": state or "(empty)", "questions": questions}
    if images:
        body["images"] = images  # base64, shared by all the questions
    r = client.post("/v1/systemone", json=body)
    if r.status_code != 200:
        raise RuntimeError(f"ollama {r.status_code}: {r.text[:300]}")
    return r.json()["answers"]


# --- the background run -----------------------------------------------------------------------------------------------


@dataclass
class Job:
    dataset: str
    decision: str
    model: str
    total: int
    max_chars: int  # text items: how much of each is sent
    modality: str = "text"
    max_side: int = 512  # image items: the longer side, in pixels, each is shrunk to
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    done: int = 0  # items processed, failures included
    failed: int = 0
    state: str = "running"  # running | done | cancelled | error
    error: str = ""
    started: float = field(default_factory=time.time)
    finished: float | None = None
    secs_per_item: float | None = None  # smoothed, for the ETA
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> dict:
        left = self.total - self.done
        eta = left * self.secs_per_item if self.secs_per_item and self.state == "running" else None
        return {
            "id": self.id, "dataset": self.dataset, "decision": self.decision, "model": self.model, "total": self.total,
            "done": self.done, "failed": self.failed, "state": self.state, "error": self.error, "started": self.started,
            "finished": self.finished, "eta_seconds": eta, "max_chars": self.max_chars, "modality": self.modality,
            "max_side": self.max_side,
        }  # fmt: skip


_job: Job | None = None
_lock = threading.Lock()


def current_job() -> Job | None:
    return _job


def start_job(
    dataset: str, decision: str, questions: dict, model: str, ids: list[int], values: list[str], max_chars: int,
    modality: str = "text", max_side: int = 512,
) -> Job:  # fmt: skip
    """Score `values` (the texts, or the image paths, of the items `ids`) in a background thread. One run at a time:
    the model is the bottleneck."""
    global _job
    with _lock:
        if _job is not None and _job.state == "running":
            raise RuntimeError(f"a run is already going ({_job.decision} on {_job.dataset}); cancel it first")
        job = _job = Job(dataset, decision, model, len(ids), max_chars, modality, max_side)
    threading.Thread(target=_run, args=(job, questions, ids, values), daemon=True).start()
    return job


def _run(job: Job, questions: dict, ids: list[int], values: list[str]) -> None:
    rows: list[dict] = []
    bad_in_a_row = 0
    try:
        with httpx.Client(base_url=ollama_host(), timeout=900) as client:
            for item_id, value in zip(ids, values):
                if job.cancel.is_set():
                    job.state = "cancelled"
                    break
                t = time.perf_counter()
                try:
                    if job.modality == "image":  # encoded here, one at a time, not all up front
                        answers = ask(client, job.model, IMAGE_STATE, questions, [encode_image(value, job.max_side)])
                    else:
                        answers = ask(client, job.model, value[: job.max_chars], questions)
                    rows.append(flatten(job.decision, questions, answers, job.model, item_id))
                    bad_in_a_row = 0
                except (RuntimeError, httpx.HTTPError, KeyError, ValueError, OSError, Image.DecompressionBombError) as e:
                    job.failed += 1
                    bad_in_a_row += 1
                    job.error = f"item {item_id}: {e}"
                    if bad_in_a_row >= 5:
                        job.state = "error"
                        break
                dt = time.perf_counter() - t
                job.secs_per_item = dt if job.secs_per_item is None else 0.9 * job.secs_per_item + 0.1 * dt
                job.done += 1
                if len(rows) >= SAVE_EVERY:
                    merge_results(job.dataset, job.decision, rows)
                    rows = []
    except Exception as e:  # noqa: BLE001 - a thread must not die silently; the error is shown in the UI
        job.state, job.error = "error", f"{type(e).__name__}: {e}"
    finally:
        try:
            merge_results(job.dataset, job.decision, rows)
        except Exception as e:  # noqa: BLE001
            job.state, job.error = "error", f"could not save the results: {type(e).__name__}: {e}"
        if job.state == "running":
            job.state = "done"
        job.finished = time.time()
