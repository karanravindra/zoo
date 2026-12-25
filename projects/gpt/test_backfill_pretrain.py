import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from backfill_pretrain import LEGACY, NEW_LEGACY, PRIOR_LEGACY, additions, backfill


class BackfillTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "abc123"
        self.run.mkdir()
        self.path = self.run / "config.json"
        self.config = dict(tokenizer="base", mix="wiki=1", vocab_size=4096,
                           dim=256, n_layers=6, block_size=256, global_batch=16384,
                           unknown={"keep": None})
        self.envelope = {"project": "gpt", "stage": "pretrain", "config": self.config,
                         "unknown_envelope": {"preserve": [1, None]}}
        self.original = json.dumps(self.envelope).encode()
        self.path.write_bytes(self.original)

    def test_preview_apply_idempotent(self):
        backfill(self.root, ("abc123",))
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse((self.run / "config.json.pretrain-backfill.bak").exists())
        backfill(self.root, ("abc123",), True)
        self.assertEqual(json.loads(self.path.read_text()),
                         {**self.envelope, "config": {**self.config, **LEGACY}})
        backup = self.run / "config.json.pretrain-backfill.bak"
        self.assertEqual(backup.read_bytes(), self.original)
        modified = self.path.read_bytes()
        backfill(self.root, ("abc123",), True)
        self.assertEqual(self.path.read_bytes(), modified)
        self.assertEqual(backup.read_bytes(), self.original)

    def test_skip_ambiguous_or_other_stage(self):
        for config in ({**self.envelope, "config": {**self.config, "attention": "mla"}},
                       {**self.envelope, "config": {**self.config, "midtrain": "parent"}},
                       {**self.envelope, "config": {**self.config, "base_ckpt": "parent"}},
                       {**self.envelope, "project": "other"},
                       {**self.envelope, "stage": "sft"},
                       {**self.envelope, "config": {"dim": 256}},
                       self.config, []):
            self.assertEqual(additions(config), {})

    def test_reject_bad_ids_before_writing(self):
        for ids in [(), ("abc123", "../bad"), ("abc123", "abc123"), ("",)]:
            with self.assertRaises(ValueError):
                backfill(self.root, ids, True)
            self.assertEqual(self.path.read_bytes(), self.original)

    def test_backup_never_overwritten(self):
        backup = self.run / "config.json.pretrain-backfill.bak"
        backup.write_text("prior")
        with self.assertRaises(FileExistsError):
            backfill(self.root, ("abc123",), True)
        self.assertEqual(backup.read_text(), "prior")
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_architecture_pass_preserves_prior_backup(self):
        prior = {**self.envelope, "config": {**self.config, **PRIOR_LEGACY, "smear": True}}
        original = json.dumps(prior).encode()
        self.path.write_bytes(original)
        old_backup = self.run / "config.json.pretrain-backfill.bak"
        old_backup.write_bytes(b"earlier")
        self.assertEqual(additions(prior), {k: v for k, v in NEW_LEGACY.items() if k != "smear"})
        backfill(self.root, ("abc123",), True)
        self.assertEqual(old_backup.read_bytes(), b"earlier")
        self.assertEqual((self.run / "config.json.architecture-backfill.bak").read_bytes(), original)
        self.assertTrue(json.loads(self.path.read_text())["config"]["smear"])

    def test_symlink_rejected(self):
        (self.root / "link").symlink_to(self.run, target_is_directory=True)
        with self.assertRaises(ValueError):
            backfill(self.root, ("link",), True)
        self.assertEqual(self.path.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
