"""Conservative, offline backfill of explicitly selected legacy GPT pretrain configs.

Older options must either all be absent or all have their historical defaults.
New options are filled individually without overwriting existing values.
No W&B access is performed; local JSON is not a W&B sync mechanism.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import tyro

from zoo.paths import runs_root


# Historical behavior, not measurements. Keep these fixed if Config defaults change.
PRIOR_LEGACY = {
    "attention": "mha",
    "kv_rank": 128,
    "rope_dim": 32,
    "attn_gate": False,
    "qk_norm": False,
    "untie_step": 0,
    "fast_ema": False,
    "fast_doc_mask": False,
    "midtrain": "",
    "corpus_manifest": "",
    "corpus_sha256": "",
}
NEW_LEGACY = {
    "delta_net_layers": "",
    "mhc_streams": 0,
    "mhc_iters": 10,
    "register_count": 0,
    "register_every": 0,
    "ngram_order": 0,
    "ngram_buckets": 4096,
    "smear": False,
    "value_residual": False,
    "value_embeddings": False,
}
LEGACY = PRIOR_LEGACY | NEW_LEGACY
ID = re.compile(r"[a-zA-Z0-9_-]+\Z")
PRETRAIN_MARKERS = {"tokenizer", "mix", "vocab_size", "dim", "n_layers", "block_size", "global_batch"}
OTHER_STAGE_MARKERS = {"base_ckpt", "sft_ckpt", "ckpt", "ckpts"}


def additions(envelope: object) -> dict:
    """Return only safe additions; an empty mapping means no automatic migration."""
    if not isinstance(envelope, dict) or envelope.get("project") != "gpt" or envelope.get("stage") != "pretrain":
        return {}
    config = envelope.get("config")
    if not isinstance(config, dict):
        return {}
    if not PRETRAIN_MARKERS <= config.keys() or OTHER_STAGE_MARKERS & config.keys():
        return {}
    present = PRIOR_LEGACY.keys() & config.keys()
    if present and (len(present) != len(PRIOR_LEGACY) or any(config[k] != v for k, v in PRIOR_LEGACY.items())):
        return {}
    return {k: v for k, v in LEGACY.items() if k not in config}


def backfill(root: Path, run_ids: tuple[str, ...], apply: bool = False) -> None:
    if not run_ids or len(set(run_ids)) != len(run_ids) or any(not ID.fullmatch(i) or i in {".", ".."} for i in run_ids):
        raise ValueError("supply unique run IDs containing only letters, digits, underscores or hyphens")
    root = root.resolve(strict=True)
    for run_id in run_ids:
        run_dir = root / run_id
        path = run_dir / "config.json"
        if run_dir.is_symlink() or path.is_symlink() or path.resolve(strict=True).parent != run_dir:
            raise ValueError(f"unsafe run path: {path}")
        original = path.read_bytes()
        config = json.loads(original)
        changes = additions(config)
        if not changes:
            print(f"{run_id}: skipped (not an unambiguously legacy pretrain config)")
            continue
        print(f"{run_id}: {'apply' if apply else 'would add'} {json.dumps(changes, sort_keys=True)}")
        if not apply:
            continue
        # Runs from the earlier pass already have its backup; never reuse it.
        prior_complete = PRIOR_LEGACY.keys() <= config["config"].keys()
        backup = run_dir / ("config.json.architecture-backfill.bak" if prior_complete else "config.json.pretrain-backfill.bak")
        # Exclusive creation ensures an earlier backup is never overwritten.
        with backup.open("xb") as f:
            f.write(original)
        updated = {**config, "config": {**config["config"], **changes}}
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, prefix=".config-backfill-", delete=False) as f:
                tmp = Path(f.name)
                json.dump(updated, f, indent=2, ensure_ascii=False)
                f.write("\n")
            if path.read_bytes() != original:
                raise RuntimeError(f"{path} changed during backfill; original retained in {backup}")
            os.chmod(tmp, path.stat().st_mode & 0o777)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


@dataclass
class Command:
    """Preview selected legacy GPT run configs; --apply writes local backups and updates."""

    run_ids: tuple[str, ...] = ()  # explicit run IDs, never all runs
    root: Path = runs_root("gpt")  # directory containing run IDs
    apply: bool = False  # write config.json after creating an exclusive backup


if __name__ == "__main__":
    cfg = tyro.cli(Command)
    backfill(cfg.root, cfg.run_ids, cfg.apply)
