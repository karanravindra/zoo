import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import unittest
from tempfile import TemporaryDirectory

import torch

from corpus_manifest import build, sha256, verify_corpus


def source(root, train='train', val='val'):
    root.mkdir()
    (root / 'tokenizer.json').write_text('tokenizer')
    for split, group, start in [('train', train, 0), ('validation', val, 100)]:
        d = root / split
        d.mkdir()
        np.save(d / 'tokens.npy', np.arange(start, start + 41, dtype=np.uint16))
        (d / 'meta.json').write_text(json.dumps({'length': 41}))
        (d / 'groups.json').write_text(json.dumps([group]))
    return {'root': str(root), 'category': 'web', 'revision': 'rev', 'license': 'license'}


def fixture(tmp_path, name='one', train='train', val='val'):
    s = source(tmp_path / name, train, val)
    spec = tmp_path / (name + '.json')
    spec.write_text(json.dumps({'sources': {name: s}, 'target_tokens': 32}))
    manifest = tmp_path / (name + '-manifest.json')
    build(spec, manifest)
    cfg = SimpleNamespace(corpus_manifest=str(manifest), corpus_sha256='', midtrain='', mix_weights={name: 1.0}, block_size=4, global_batch=8, max_steps=4)
    return cfg, {name: Path(s['root'])}


class CorpusManifestTests(unittest.TestCase):
  def setUp(self):
    self.tmp = TemporaryDirectory(dir="/tmp/opencode")
    self.addCleanup(self.tmp.cleanup)
    self.tmp_path = Path(self.tmp.name)

  def test_identity_and_capacity(self):
    tmp_path = self.tmp_path
    cfg, roots = fixture(tmp_path)
    result = verify_corpus(cfg, roots)
    assert result['capacity_tokens'] == 40
    cfg.corpus_sha256 = result['manifest_sha256']
    cfg.max_steps = 6
    with self.assertRaisesRegex(ValueError, 'capacity'):
        verify_corpus(cfg, roots)
    cfg.max_steps = 4
    np.save(roots['one'] / 'train' / 'tokens.npy', np.ones(41, dtype=np.uint16))
    with self.assertRaisesRegex(ValueError, 'artifacts differ'):
        verify_corpus(cfg, roots)


  def test_heldout_overlap_and_immutable(self):
    tmp_path = self.tmp_path
    s = source(tmp_path / 'a', 'shared', 'shared')
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'sources': {'a': s}, 'target_tokens': 8}))
    with self.assertRaisesRegex(ValueError, 'overlap'):
        build(spec, tmp_path / 'manifest.json')
    (tmp_path / 'a' / 'validation' / 'groups.json').write_text('["heldout"]')
    build(spec, tmp_path / 'manifest.json')
    with self.assertRaises(FileExistsError):
        build(spec, tmp_path / 'manifest.json')


  def test_stage_separation_and_parent_identity(self):
    tmp_path = self.tmp_path
    parent, _ = fixture(tmp_path, 'old', 'old-train', 'heldout')
    child, roots = fixture(tmp_path, 'new', 'new-train', 'heldout')
    # Change the child shard so exact-content detection does not reject it.
    np.save(roots['new'] / 'train' / 'tokens.npy', np.arange(41, dtype=np.uint16) + 10)
    spec = tmp_path / 'new.json'
    Path(child.corpus_manifest).unlink()
    build(spec, Path(child.corpus_manifest))
    ckpt = tmp_path / 'parent.ckpt'
    child.midtrain = str(ckpt)
    torch.save({'hyper_parameters': {'cfg': {'corpus_manifest': parent.corpus_manifest, 'corpus_sha256': sha256(Path(parent.corpus_manifest))}}}, ckpt)
    verify_corpus(child, roots, ckpt)
    (roots['new'] / 'train' / 'groups.json').write_text('["old-train"]')
    Path(child.corpus_manifest).unlink()
    build(spec, Path(child.corpus_manifest))
    with self.assertRaisesRegex(ValueError, 'parent and child'):
        verify_corpus(child, roots, ckpt)
    Path(parent.corpus_manifest).write_text('{}')
    with self.assertRaisesRegex(ValueError, 'identity-matched'):
        verify_corpus(child, roots, ckpt)

  def test_source_metadata_validation_only(self):
    tmp_path = self.tmp_path
    s = source(tmp_path / 'source')
    s['license'] = ''
    spec = tmp_path / 'invalid.json'
    spec.write_text(json.dumps({'sources': {'source': s}, 'target_tokens': 8}))
    with self.assertRaisesRegex(ValueError, 'missing license'):
      build(spec, tmp_path / 'manifest.json')
