"""Cheap, offline tests of the bounded synthetic prose pilot."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from prep.context_documents import (
    FAMILY_CAP, FAMILIES, MAX_DOCUMENTS, PATTERN_CAP, Config, _state,
    documents, main,
)


class ContextDocumentTests(unittest.TestCase):
    def test_determinism_caps_and_collisions(self):
        docs = list(documents(MAX_DOCUMENTS, 11))
        self.assertEqual(docs, list(documents(MAX_DOCUMENTS, 11)))
        self.assertNotEqual(docs, list(documents(MAX_DOCUMENTS, 12)))
        self.assertEqual(len({d["text"] for d in docs}), MAX_DOCUMENTS)
        family_counts = Counter(d["provenance"]["family"] for d in docs)
        groups = {d["group"] for d in docs}
        pattern_counts = Counter((d["provenance"]["family"], d["provenance"]["pattern"]) for d in docs)
        self.assertEqual(family_counts, {f: FAMILY_CAP for f in FAMILIES})
        self.assertEqual(groups, {f"context-pilot-v1:{f}" for f in FAMILIES})
        self.assertTrue(all(n <= PATTERN_CAP for n in pattern_counts.values()))
        for family in FAMILIES:
            states = [json.dumps(d["provenance"]["state"], sort_keys=True)
                      for d in docs if d["provenance"]["family"] == family]
            self.assertEqual(len(states), len(set(states)))

    def test_structured_state_and_rendered_totals(self):
        for doc in documents(MAX_DOCUMENTS, 4):
            p = doc["provenance"]
            s = p["state"]
            if p["family"] == "observatory":
                self.assertEqual(s["initial"] - s["removed"] + s["added"], s["final"])
                total = s["final"]
            elif p["family"] == "theatre":
                self.assertEqual(s["first"] + s["replacement"], s["total"])
                total = s["total"]
            else:
                self.assertEqual(s["upstream"] - s["diverted"] + s["rain"], s["downstream"])
                total = s["downstream"]
            self.assertIn(str(total), doc["text"])
            self.assertGreaterEqual(doc["text"].count("."), 4)
        with self.assertRaises(ValueError):
            _state("unknown", (2, 3, 4))

    def test_jsonl_exclusive_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.jsonl"
            main(Config(path, 7, 5))
            data = path.read_bytes()
            self.assertEqual([json.loads(line) for line in data.splitlines()], list(documents(7, 5)))
            with self.assertRaises(FileExistsError):
                main(Config(path, 7, 5))
            self.assertEqual(path.read_bytes(), data)
            for count in (0, -1, MAX_DOCUMENTS + 1):
                missing = Path(tmp) / f"bad-{count}"
                with self.assertRaises(ValueError):
                    main(Config(missing, count, 0))
                self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
