"""Offline, immutable development diagnostic artifacts and reference validation."""

import hashlib
import json
import tempfile
from pathlib import Path


def _bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_identity():
    root = Path(__file__).resolve().parents[1]
    names = ("evaluation/diagnostics.py", "evaluation/diagnostic_data.py", "evaluation/diagnostic_score.py", "evaluation/diagnostic_report.py",
             "model.py", "loading.py", "data.py", "posttrain/chat.py", "posttrain/sft_data.py", "evaluation/evals.py", "nll.py")
    return {Path(name).name: _hash(root / name) for name in names}


def _read_reference(directory, expected):
    directory = directory.resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != 1:
        raise ValueError("reference has an unsupported manifest")
    for key in ("scenarios_sha256", "settings", "code"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"reference provenance mismatch: {key}")
    for name in ("scenarios.jsonl", "rows.jsonl", "summary.json", "report.md"):
        if _hash(directory / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"reference artifact hash mismatch: {name}")
    if _hash(directory / "scenarios.jsonl") != manifest["scenarios_sha256"]:
        raise ValueError("reference scenario hash mismatch")
    if _hash(Path(manifest["checkpoint"]["path"])) != manifest["checkpoint"]["sha256"]:
        raise ValueError("reference checkpoint hash mismatch")
    with (directory / "rows.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return rows, {"path": str(directory), "manifest_sha256": _hash(directory / "manifest.json")}


def run_diagnostics(cfg):
    from evaluation.diagnostic_data import scenarios
    from evaluation.diagnostic_report import markdown, summarize
    from evaluation.diagnostic_score import score_scenarios

    if cfg.batch_size < 1 or cfg.max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be positive")
    ckpt = cfg.ckpt.resolve(strict=True)
    if not ckpt.is_file():
        raise ValueError("ckpt must be a checkpoint file")
    items = list(scenarios(cfg.tier, cfg.seed))
    scenario_bytes = b"".join(_bytes(item) for item in items)
    settings = {key: getattr(cfg, key) for key in ("mode", "tier", "seed", "batch_size", "max_new_tokens", "device")}
    manifest = {
        "version": 1,
        "checkpoint": {"path": str(ckpt), "sha256": _hash(ckpt)},
        "scenarios_sha256": hashlib.sha256(scenario_bytes).hexdigest(),
        "settings": settings,
        "code": _code_identity(),
    }
    reference, reference_info = (None, None)
    if cfg.reference is not None:
        reference, reference_info = _read_reference(cfg.reference, manifest)
    rows = list(score_scenarios(items, ckpt, cfg.mode, cfg.batch_size, cfg.max_new_tokens, cfg.device))
    if _hash(ckpt) != manifest["checkpoint"]["sha256"]:
        raise ValueError("checkpoint changed while scoring")
    summary = summarize(rows, reference=reference)
    report = markdown(summary)
    run = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent
    if cfg.output is None:
        parent = run / "diagnostics"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="diagnostic-", dir=parent))
    else:
        out = cfg.output
        out.mkdir(parents=True, exist_ok=False)
    contents = {
        "scenarios.jsonl": scenario_bytes,
        "rows.jsonl": b"".join(_bytes(row) for row in rows),
        "summary.json": _bytes(summary),
        "report.md": report.encode("utf-8"),
    }
    for name, content in contents.items():
        with (out / name).open("xb") as stream:
            stream.write(content)
    manifest["reference"] = reference_info
    manifest["artifacts_sha256"] = {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()}
    with (out / "manifest.json").open("xb") as stream:
        stream.write(_bytes(manifest))
    print(f"Diagnostic results: {out}")
    return out
