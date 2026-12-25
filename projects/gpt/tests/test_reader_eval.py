"""Synthetic CPU-only reader scoring and selection tests."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from posttrain import reader_eval as ev


class ReaderEvalTests(unittest.TestCase):
    def test_reward_is_conservative_and_distinct_from_em(self):
        self.assertTrue(ev.reward(" The  Blue CAT. ", True, ["blue cat"]))
        for answer, ref in [("-3", "3"), ("3.5", "35"), ("5%", "5"), ("5 kg", "5"),
                            ("red, blue", "red blue"), ("red/blue", "red blue"),
                            ("", ""), ("the.", "a"), ("<|im_start|>ok", "ok"),
                            ("ok\x00", "ok")]:
            with self.subTest(answer=answer, ref=ref):
                self.assertFalse(ev.reward(answer, True, [ref]))
        self.assertFalse(ev.reward("ok", False, ["ok"]))
        self.assertTrue(ev.exact_match("-3", ["3"]))
        self.assertEqual(ev.token_f1("blue cat", ["red dog", "blue dog"]), 0.5)

    def test_groups_and_sample_pair_label(self):
        samples = [dict(passed=i < 2, em=i < 2, f1=float(i < 2), ended=True, tokens=1) for i in range(4)]
        rows = [dict(task="passage", pair_id="p", samples=samples),
                dict(task="short", pair_id="p", samples=[dict(s, passed=False) for s in samples])]
        stats = ev.summarize(rows, "samples", 4)
        self.assertEqual(stats["pass_at_1"], 0.25)
        self.assertEqual(stats["unbiased_pass_at_4"], 0.5)
        self.assertNotIn("unbiased_pass_at_32", stats)
        self.assertEqual(stats["overall_mixed_rate"], 0.5)
        self.assertEqual(stats["rl_eligible_mixed_rate"], 1)
        self.assertTrue(stats["rl_eligible_trial_gate"])
        self.assertIn("paired_first_sample_both_correct", stats)
        self.assertNotIn("paired_both_correct", stats)

    def test_discovery_and_test_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "checkpoints"
            d.mkdir()
            for step in (800, 400):
                (d / f"reader-step={step}.ckpt").touch()
            self.assertEqual([p.stem for p in ev.checkpoints([root], "dev")], ["reader-step=400", "reader-step=800"])
            with self.assertRaises(ValueError):
                ev.checkpoints([root], "test")
            self.assertEqual(len(ev.checkpoints([d / "reader-step=400.ckpt"], "test")), 1)

    def test_first_stop(self):
        class Net:
            tok_emb = SimpleNamespace(weight=torch.zeros(1))

            def generate(self, x, n, **kwargs):
                assert kwargs["top_k"] is None
                return torch.cat((x, torch.tensor([[88, 9, 9], [66, 67, 9]])), dim=1)

        class Tok:
            def decode(self, tokens):
                return bytes(tokens)

        with patch.object(ev, "chat_prompt", return_value=[1, 2]), patch.object(ev, "special_id", return_value=9):
            case = dict(id="x", messages=[dict(role="user", content="q")], answers=["X"])
            result = ev.generate(SimpleNamespace(net=Net(), cfg=SimpleNamespace(block_size=20)), Tok(), case, 2, 3, 1)
        self.assertEqual([r["tokens"] for r in result], [1, 2])
        self.assertTrue(result[0]["ended"] and result[0]["passed"])

    def test_mismatched_metadata(self):
        cfg = SimpleNamespace(tokenizer="base", vocab_size=123)
        self.assertEqual(ev.check_data_model({"mix": "reader-v1", "tokenizer": "base", "vocab_size": 123}, cfg, None), ("base", 123))
        self.assertEqual(ev.check_data_model({"mix": "reader-v2", "tokenizer": "base", "vocab_size": 123}, cfg, None), ("base", 123))
        for data, previous in [({"mix": "other"}, None), ({"tokenizer": "other"}, None),
                               ({"vocab_size": 456}, None), ({}, ("other", 123))]:
            with self.subTest(data=data, previous=previous), self.assertRaises(ValueError):
                ev.check_data_model(data, cfg, previous)

    def test_handoff_ranking_rng_and_rl_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "checkpoints"
            directory.mkdir()
            paths = [directory / "reader-step=400.ckpt", directory / "reader-step=800.ckpt"]
            for path in paths:
                path.touch()
            data = root / "data.json"
            case = dict(id="1", task="passage", messages=[dict(role="user", content="q")], answers=["ok"])
            data.write_text(json.dumps(dict(mix="reader-v1", tokenizer="base", vocab_size=42,
                                            dev_cases=[case], test_cases=[case], rl_cases=[case])))
            cfg = SimpleNamespace(ckpts=[root], data=data, split="dev", limit=0, samples=32,
                                  sample_top=2, group_size=8, max_new_tokens=10, seed=17, wandb=False)
            seen = []

            def load(path, device):
                return SimpleNamespace(path=path, cfg=SimpleNamespace(tokenizer="base", vocab_size=42))

            def generate(model, tok, row, count, budget, temperature):
                if temperature:
                    seen.append(torch.rand(1).item())
                passed = temperature and model.path == paths[1]
                return [dict(answer="ok", ended=True, tokens=1, em=bool(passed), passed=bool(passed), f1=float(passed))] * count

            with patch.object(ev, "load_scoring_model", side_effect=load), patch.object(ev, "load_tokenizer"), \
                    patch.object(ev, "generate", side_effect=generate), contextlib.redirect_stdout(io.StringIO()) as stdout:
                ev.run_reader_eval(cfg)
                self.assertEqual(seen[0], seen[1])
                self.assertEqual((root / "reader_eval/selected.txt").read_text(), str(paths[1].resolve()) + "\n")
                reports = [json.loads(p.read_text()) for p in (root / "reader_eval").glob("*/*.json")]
                self.assertTrue(all(r["recommendation"] == str(paths[1].resolve()) for r in reports))
                (root / "reader_eval/selected.txt").write_text("unchanged\n")
                cfg.ckpts, cfg.split = paths, "dev"
                ev.run_reader_eval(cfg)
                self.assertEqual((root / "reader_eval/selected.txt").read_text(), "unchanged\n")
                cfg.ckpts, cfg.split, cfg.samples = [paths[0]], "rl", 8
                ev.run_reader_eval(cfg)
                self.assertIn("NO-GO", stdout.getvalue())
                cfg.split, cfg.samples = "test", 0
                ev.run_reader_eval(cfg)
                reports = [json.loads(p.read_text()) for p in (root / "reader_eval").glob("*/*.json")]
                test_report = next(r for r in reports if r["metadata"]["split"] == "test")
                self.assertIsNone(test_report["recommendation"])
                self.assertIsNone(test_report["ranking"])


if __name__ == "__main__":
    unittest.main()
