import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import data
import prepare


def check_import_exact_dedup_and_protected(tmp_path):
    rows = [
        {"text": "Same document", "group": "a", "author": "A"},
        {"text": "  SAME   DOCUMENT ", "group": "a"},
        {"text": "benchmark", "group": "b"},
        {"text": "another document", "group": "c"},
    ]
    protected = [{"text": "BENCHMARK"}]

    def make_file(name, value):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in value))
        return {"path": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    entry = make_file("source.jsonl", rows)
    ref = make_file("protected.jsonl", protected)
    manifest = {"sources": [{"name": "local-books", "category": "books", "revision": "v1", "license": "test", "files": [entry]}], "protected": [ref]}
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest))
    prepare.import_sources(prepare.ImportSources(p, validation_fraction=0.5))
    root = data.raw_dir("local-books")
    meta = json.loads((root / "meta.json").read_text())
    assert meta["dropped"]["duplicate"] == 1
    assert meta["dropped"]["protected"] == 1
    assert meta["train"]["docs"] + meta["validation"]["docs"] == 2
    assert prepare.parse_mix("local-books=1") == {"local-books": 1}
    assert len((root / "provenance.jsonl").read_text().splitlines()) == 2
    for split in ("train", "validation"):
        assert json.loads((root / split / "groups.json").read_text())
    assert meta["source_manifest"]["sources"][0]["name"] == "local-books"
    with unittest.TestCase().assertRaisesRegex(ValueError, "overwrite"):
        prepare.import_sources(prepare.ImportSources(p))


def check_reject_bad_hash(tmp_path):
    (tmp_path / "data.jsonl").write_text('{"text":"a","group":"a"}\n')
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"sources": [{"name": "docs", "category": "documentation-qa", "revision": "v1", "license": "test", "files": [{"path": "data.jsonl", "sha256": "0" * 64}]}]}))
    with unittest.TestCase().assertRaisesRegex(ValueError, "sha256"):
        prepare.import_sources(prepare.ImportSources(p))


class SourcePrepTests(unittest.TestCase):
    def test_import(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            with patch.object(data, "DATA_ROOT", Path(tmp)):
                check_import_exact_dedup_and_protected(Path(tmp))

    def test_hash(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            with patch.object(data, "DATA_ROOT", Path(tmp)):
                check_reject_bad_hash(Path(tmp))


if __name__ == "__main__":
    unittest.main()
