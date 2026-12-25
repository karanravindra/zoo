"""Freeze encoded corpus identity and conservatively preflight one-pass training capacity.

Build input is JSON: {"sources": {name: {"root": "...", "revision": "...",
"license": "...", "category": "..."}}, "target_tokens": 50000000000}.
Each train/validation split must contain groups.json: a nonempty JSON list of
stable, globally comparable provenance group IDs, supplied by the data builder.
These declarations are not a semantic or near-duplicate decontamination audit.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import tyro


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _split(root: Path, name: str) -> dict:
    d = root / name
    meta_path = d / 'meta.json'
    meta = json.loads(meta_path.read_text())
    groups_path = d / 'groups.json'
    groups = json.loads(groups_path.read_text())
    if not isinstance(groups, list) or not groups or any(not isinstance(x, str) or not x for x in groups) or len(set(groups)) != len(groups):
        raise ValueError(f'{groups_path}: expected nonempty unique provenance group IDs')
    entries = meta.get('shards', [{'file': 'tokens.npy', 'length': meta['length']}])
    if not entries:
        raise ValueError(f'{d}: no shards')
    shards = []
    for entry in entries:
        rel = Path(entry['file'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'{d}: unsafe shard path {rel}')
        path = d / rel
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        if a.ndim != 1 or a.dtype.kind != 'u' or len(a) != entry['length']:
            raise ValueError(f'{path}: invalid shard shape, dtype or length')
        shards.append({'file': str(rel), 'length': len(a), 'dtype': a.dtype.str, 'sha256': sha256(path)})
    length = sum(s['length'] for s in shards)
    if length != meta['length']:
        raise ValueError(f'{d}: shard lengths do not match metadata')
    return {'length': length, 'meta_sha256': sha256(meta_path), 'groups_sha256': sha256(groups_path), 'groups': sorted(groups), 'shards': shards}


def _inventory(sources: dict) -> dict:
    out = {}
    tokenizer = None
    for name, source in sorted(sources.items()):
        root = Path(source['root'])
        for key in ('revision', 'license', 'category'):
            if not source.get(key):
                raise ValueError(f'{name}: missing {key}')
        digest = sha256(root / 'tokenizer.json')
        if tokenizer is not None and tokenizer != digest:
            raise ValueError(f'{name}: tokenizer differs across sources')
        tokenizer = digest
        out[name] = {'revision': source['revision'], 'license': source['license'], 'category': source['category'], 'tokenizer_sha256': digest,
                     'train': _split(root, 'train'), 'validation': _split(root, 'validation')}
    if not out:
        raise ValueError('no sources')
    _check_groups(out)
    return out


def _check_groups(sources: dict) -> None:
    train, heldout = set(), set()
    for s in sources.values():
        if train.intersection(s['train']['groups']):
            raise ValueError('training provenance groups overlap across sources')
        train.update(s['train']['groups'])
        heldout.update(s['validation']['groups'])
    if overlap := train & heldout:
        raise ValueError(f'train/validation provenance groups overlap: {sorted(overlap)[:5]}')
    # Identical shards from different sources can otherwise be counted twice.
    seen = set()
    heldout_shards = {shard['sha256'] for s in sources.values() for shard in s['validation']['shards']}
    for s in sources.values():
        for shard in s['train']['shards']:
            if shard['sha256'] in heldout_shards:
                raise ValueError('identical train/validation shards')
            if shard['sha256'] in seen:
                raise ValueError('identical training shards counted more than once')
            seen.add(shard['sha256'])


def build(spec: Path, out: Path) -> dict:
    definition = json.loads(spec.read_text())
    target = definition.get('target_tokens', 50_000_000_000)
    if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
        raise ValueError('target_tokens must be a positive integer')
    result = {'version': 1, 'target_tokens': target, 'sources': _inventory(definition['sources'])}
    # Exclusive creation avoids silently replacing a previously frozen manifest.
    with out.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
    return result


def _read_manifest(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result.get('version') != 1 or not isinstance(result.get('sources'), dict) or not result['sources']:
        raise ValueError(f'{path}: unsupported or empty manifest')
    _check_groups(result['sources'])
    return result


def verify_corpus(cfg, roots: dict[str, Path], parent_ckpt: Path | None = None) -> dict:
    """Verify all artifacts, stage separation and one-pass capacity; return report and manifest hash.

    Callers must store report['manifest_sha256'] as corpus_sha256 in the checkpoint's saved config,
    then compare it on resume. Group IDs are builder declarations, not proof of
    document-level or semantic disjointness.
    """
    path = Path(cfg.corpus_manifest)
    digest = sha256(path)
    if getattr(cfg, 'corpus_sha256', '') and cfg.corpus_sha256 != digest:
        raise ValueError('manifest hash differs from saved corpus_sha256')
    manifest = _read_manifest(path)
    expected = manifest['sources']
    if set(roots) != set(expected) or not set(cfg.mix_weights) <= set(expected):
        raise ValueError('manifest and roots must match and include all mixture sources')
    if hasattr(cfg, 'val_names') and not set(cfg.val_names) <= set(expected):
        raise ValueError('manifest must include all validation sources')
    definition = {n: {'root': roots[n], **{k: s[k] for k in ('revision', 'license', 'category')}} for n, s in expected.items()}
    actual = _inventory(definition)
    if actual != expected:
        raise ValueError('corpus artifacts differ from frozen manifest')
    if hasattr(cfg, 'tokenizer') and hasattr(cfg, 'vocab_size'):
        from zoo.paths import DATA_ROOT
        selected = DATA_ROOT / 'gpt' / 'tokenizers' / cfg.tokenizer / f'tokenizer-{cfg.vocab_size}.json'
        if not selected.is_file():
            selected = Path(roots[next(iter(roots))]) / 'tokenizer.json'
        if not selected.is_file():
            raise ValueError('selected tokenizer is missing from tokenizer cache and corpus root')
        if sha256(selected) != next(iter(expected.values()))['tokenizer_sha256']:
            raise ValueError('selected tokenizer differs from frozen corpus tokenizer')
    block = cfg.block_size
    batch = cfg.global_batch
    if block <= 0 or batch <= 0 or batch % block:
        raise ValueError('global_batch must be a positive multiple of block_size')
    weights = cfg.mix_weights
    if any(not math.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError('mixture weights must be finite and positive')
    windows = {n: max(0, (s['train']['length'] - 1) // block) for n, s in expected.items()}
    n = int(min(windows[k] / weights[k] for k in weights))
    # Match data.mix_plan's per-source floor, then DataLoader/optimizer batch rounding.
    planned = {k: int(n * weights[k]) for k in weights}
    capacity = sum(planned.values()) // (batch // block) * batch
    target = manifest['target_tokens']
    requested = cfg.max_steps * batch
    if cfg.max_steps <= 0:
        raise ValueError('preflight requires a positive resolved max_steps')
    print(f'One-pass capacity: {capacity:,} target tokens; manifest target: {target:,}; requested: {requested:,}')
    for k in weights:
        quota = math.ceil(target * weights[k])
        available = windows[k] * block
        print(f'  {k} ({expected[k]["category"]}): {available:,} usable targets; quota {quota:,}; planned {planned[k] * block:,}')
    if capacity < target or capacity < requested:
        raise ValueError('insufficient one-pass mixture capacity for target or requested steps')
    if any(planned[k] * block < math.ceil(target * weights[k]) for k in weights):
        raise ValueError('insufficient source quota after window rounding')
    if parent_ckpt is not None:
        if not getattr(cfg, 'midtrain', ''):
            raise ValueError('parent checkpoint verification requires midtrain configuration')
        import torch
        checkpoint = torch.load(parent_ckpt, map_location='cpu', weights_only=False)
        parent_cfg = checkpoint.get('hyper_parameters', {})
        parent_cfg = parent_cfg.get('cfg', parent_cfg)
        if not isinstance(parent_cfg, dict):
            raise ValueError('parent checkpoint lacks saved corpus configuration')
        parent_path = parent_cfg.get('corpus_manifest')
        parent_hash = parent_cfg.get('corpus_sha256')
        if not parent_path or not parent_hash or sha256(Path(parent_path)) != parent_hash:
            raise ValueError('parent checkpoint lacks an accessible, identity-matched manifest')
        parent = _read_manifest(Path(parent_path))['sources']
        if {s['tokenizer_sha256'] for s in parent.values()} != {s['tokenizer_sha256'] for s in expected.values()}:
            raise ValueError('parent and child tokenizers differ')
        old_train = {g for s in parent.values() for g in s['train']['groups']}
        new_train = {g for s in expected.values() for g in s['train']['groups']}
        old_val = {g for s in parent.values() for g in s['validation']['groups']}
        new_val = {g for s in expected.values() for g in s['validation']['groups']}
        if old_train & (new_train | new_val) or new_train & old_val:
            raise ValueError('parent and child declared train/heldout groups overlap')
        old_shards = {x['sha256'] for s in parent.values() for x in s['train']['shards']}
        new_shards = {x['sha256'] for s in expected.values() for x in s['train']['shards']}
        old_val_shards = {x['sha256'] for s in parent.values() for x in s['validation']['shards']}
        new_val_shards = {x['sha256'] for s in expected.values() for x in s['validation']['shards']}
        if old_shards & (new_shards | new_val_shards) or new_shards & old_val_shards:
            raise ValueError('parent and child train/heldout shards overlap')
    elif getattr(cfg, 'midtrain', ''):
        raise ValueError('midtrain requires parent checkpoint verification')
    return {'manifest_sha256': digest, 'capacity_tokens': capacity, 'requested_tokens': requested, 'source_windows': windows, 'planned_windows': planned}


@dataclass
class Build:
    spec: Path
    out: Path


@dataclass
class Verify:
    manifest: Path
    spec: Path  # same source roots and metadata as the build spec
    mix: str
    tokenizer: str = 'base'
    vocab_size: int = 4096
    block_size: int = 256
    global_batch: int = 16384
    max_steps: int = 1
    parent_ckpt: Path | None = None


def main(command: Annotated[Build, tyro.conf.subcommand('build')] | Annotated[Verify, tyro.conf.subcommand('verify')]) -> None:
    if isinstance(command, Build):
        build(command.spec, command.out)
        print(f'Frozen {command.out}: {sha256(command.out)}')
    else:
        from config import Config
        sources = json.loads(command.spec.read_text())['sources']
        cfg = Config(corpus_manifest=str(command.manifest), mix=command.mix, tokenizer=command.tokenizer, vocab_size=command.vocab_size, block_size=command.block_size,
                     global_batch=command.global_batch, max_steps=command.max_steps)
        report = verify_corpus(cfg, {n: Path(s['root']) for n, s in sources.items()}, command.parent_ckpt)
        print(f'Manifest SHA-256: {report["manifest_sha256"]}')
        print('Group IDs are declarations; semantic deduplication and benchmark decontamination are not verified.')


if __name__ == '__main__':
    main(tyro.cli(Annotated[Build, tyro.conf.subcommand('build')] | Annotated[Verify, tyro.conf.subcommand('verify')]))
