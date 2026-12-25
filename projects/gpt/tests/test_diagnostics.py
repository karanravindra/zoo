"""Artifact integration tests; no models or diagnostic pipelines are run."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from config import DiagnosticConfig
from evaluation import diagnostics


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patches = (
            patch.object(diagnostics, "_code_identity", lambda: {"fixture": "identity"}),
            patch.dict(sys.modules, {
                "evaluation.diagnostic_data": types.SimpleNamespace(
                    scenarios=lambda tier, seed: [{"id": "one", "tier": tier, "seed": seed}]),
                "evaluation.diagnostic_score": types.SimpleNamespace(
                    score_scenarios=lambda items, ckpt, mode, batch_size, max_new_tokens, device:
                        (dict(item, answer=ckpt.read_text()) for item in items)),
                "evaluation.diagnostic_report": types.SimpleNamespace(
                    summarize=lambda rows, reference=None: {"count": len(rows), "reference": reference is not None},
                    markdown=lambda summary: "# Report\n"),
            }),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.checkpoint = self.root / "run" / "checkpoints" / "last.ckpt"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_text("first")

    def test_results_and_reference(self):
        first = diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint))
        second = diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint, reference=first))
        self.assertNotEqual(first, second)
        manifest = json.loads((first / "manifest.json").read_text())
        self.assertEqual(manifest["settings"]["tier"], "quick")
        self.assertTrue(json.loads((second / "summary.json").read_text())["reference"])
        self.assertTrue(json.loads((second / "manifest.json").read_text())["reference"]["manifest_sha256"])

    def test_rejects_incompatible_and_tampered_reference(self):
        first = diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint))
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint, reference=first, seed=4))
        (first / "rows.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint, reference=first))

    def test_reference_checkpoint_and_output_are_immutable(self):
        first = diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint))
        self.checkpoint.write_text("changed")
        with self.assertRaisesRegex(ValueError, "checkpoint hash mismatch"):
            diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint, reference=first))
        target = self.root / "existing"
        target.mkdir()
        with self.assertRaises(FileExistsError):
            diagnostics.run_diagnostics(DiagnosticConfig(ckpt=self.checkpoint, output=target))


class RealIntegrationTests(unittest.TestCase):
    def test_real_chat_pipeline_and_comparison(self):
        from evaluation import diagnostic_data
        from evaluation import diagnostic_score

        class Tokenizer:
            def encode(self, text):
                return types.SimpleNamespace(tolist=lambda: [1] if text == diagnostic_score.SPECIALS[0] else [2])

        model = types.SimpleNamespace(cfg=types.SimpleNamespace(block_size=1024))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run" / "checkpoints" / "last.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text("fixture checkpoint")
            with (patch.object(diagnostic_score, "load_scoring_model", return_value=model),
                  patch.object(diagnostic_score, "load_tokenizer", return_value=Tokenizer()),
                  patch.object(diagnostic_score, "generate_reply", return_value=("fixture answer", True)) as generate):
                cfg = DiagnosticConfig(ckpt=checkpoint, mode="chat", tier="smoke", device="cpu")
                first = diagnostics.run_diagnostics(cfg)
                second = diagnostics.run_diagnostics(DiagnosticConfig(
                    ckpt=checkpoint, mode="chat", tier="smoke", device="cpu", reference=first))
            rows = [json.loads(line) for line in (second / "rows.jsonl").read_text().splitlines()]
            summary = json.loads((second / "summary.json").read_text())
            manifest = json.loads((second / "manifest.json").read_text())
            self.assertEqual(len(rows), len(diagnostic_data.FAMILIES) * diagnostic_data.TIERS["smoke"])
            self.assertTrue(summary["has_reference"])
            self.assertIn("fresh/accuracy_delta", summary["overall"]["metrics"])
            self.assertIn("pair/question/both_correct_delta", summary["overall"]["metrics"])
            update = next(row for row in rows if row["family"] == "update")
            self.assertIn("generated", update["cases"][1])
            self.assertIn("gold", update["cases"][1])
            self.assertIn("# Diagnostic report", (second / "report.md").read_text())
            self.assertGreater(generate.call_count, len(rows))
            self.assertTrue({"chat.py", "sft_data.py", "evals.py", "nll.py"} <= manifest["code"].keys())


if __name__ == "__main__":
    unittest.main()
