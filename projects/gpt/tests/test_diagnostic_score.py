import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluation import diagnostic_score as ds
from evaluation import evals
from config import Config, SFTConfig
from data import EOT, IM_END, IM_START
from loading import load_scoring_model
from model import Llama


def scenario():
    return {"id": "s", "family": "f", "slices": {}, "pairs": [["x", "a", "b"]],
            "cases": [
                {"id": "a", "context": "evidence", "question": "first?", "answer": "yes",
                 "candidates": ["no", "yes"], "prompt": "first:"},
                {"id": "b", "context": "other", "question": "second?", "answer": "blue",
                 "candidates": ["blue", "red"], "prompt": "second:", "followup": "then?"}]}


class FakeScorer:
    bs = 100
    eot = 0

    def __init__(self, model, batch_tokens):
        self.calls = []

    def encode(self, text):
        return list(text.encode())

    def score(self, contexts, continuations, label):
        self.calls.append(len(contexts))
        scores = [{" no": -1., " yes": -1., " blue": -1., " red": -2.}[bytes(c).decode()]
                  for c in continuations]
        return scores, [True] * len(scores)


def test_base_batch_ties_margin_and_copy():
    source = scenario()
    scorer = FakeScorer(None, 0)
    model = SimpleNamespace(cfg=SimpleNamespace(block_size=100))
    with patch.object(ds, "load_scoring_model", return_value=model), patch.object(ds, "Scorer", return_value=scorer):
        result = list(ds.score_scenarios([source], Path("fake.ckpt"), "base", 3, 4, "cpu"))[0]
    a, b = result["cases"]
    assert scorer.calls == [3, 1]
    assert a["fresh"]["prediction"] == "no" and a["fresh"]["tied"]
    assert a["fresh"]["margin"] == 0 and not a["fresh"]["correct"]
    assert b["fresh"]["margin"] == 1 and b["fresh"]["correct"]
    assert "fresh" not in source["cases"][0]
    json.dumps(result, allow_nan=False)


def test_chat_uses_full_replies_and_both_histories():
    model = SimpleNamespace(cfg=SimpleNamespace(block_size=100))
    histories = []

    def prompt(tok, messages):
        histories.append(messages)
        return [1, 2]

    replies = iter([("Yes indeed", True), (" BLUE ", True), ("red", False), ("blue", True)])
    with patch.object(ds, "load_scoring_model", return_value=model), patch.object(ds, "load_tokenizer"), \
         patch.object(ds, "chat_prompt", side_effect=prompt), patch.object(ds, "generate_reply", side_effect=lambda *a, **k: next(replies)):
        result = list(ds.score_scenarios([scenario()], Path("fake.ckpt"), "chat", 2, 5, "cpu"))[0]
    a, b = result["cases"]
    assert not a["fresh"]["correct"] and b["fresh"]["correct"]
    assert not b["generated"]["correct"] and b["gold"]["correct"]
    assert histories[2][1]["content"] == "Yes indeed"
    assert histories[3][1]["content"] == "yes"
    assert histories[2][2]["content"] == "then?"


def test_context_limit_and_nonfinite():
    model = SimpleNamespace(cfg=SimpleNamespace(block_size=2))
    with patch.object(ds, "load_scoring_model", return_value=model), patch.object(ds, "load_tokenizer"), \
         patch.object(ds, "chat_prompt", return_value=[1, 2]):
        with unittest.TestCase().assertRaisesRegex(ValueError, "context"):
            list(ds.score_scenarios([scenario()], Path("fake.ckpt"), "chat", 1, 1, "cpu"))
    scorer = FakeScorer(None, 0)
    scorer.score = lambda *args: ([float("nan")], [True])
    with unittest.TestCase().assertRaisesRegex(ValueError, "non-finite"):
        ds._base(scenario(), scorer, 1)


def test_base_rejects_overlength():
    scorer = FakeScorer(None, 0)
    scorer.bs = 2
    with unittest.TestCase().assertRaisesRegex(ValueError, "context"):
        ds._base(scenario(), scorer, 2)


class DiagnosticScoreTests(unittest.TestCase):
    def test_base_batch_ties_margin_and_copy(self):
        test_base_batch_ties_margin_and_copy()

    def test_chat_uses_full_replies_and_both_histories(self):
        test_chat_uses_full_replies_and_both_histories()

    def test_context_limit_and_nonfinite(self):
        test_context_limit_and_nonfinite()

    def test_base_rejects_overlength(self):
        test_base_rejects_overlength()

    def test_equal_histories_only_generate_once(self):
        model = SimpleNamespace(cfg=SimpleNamespace(block_size=100))
        with patch.object(ds, "load_scoring_model", return_value=model), patch.object(ds, "load_tokenizer"), \
             patch.object(ds, "chat_prompt", return_value=[1]), \
             patch.object(ds, "generate_reply", side_effect=[("yes", True), ("blue", True), ("blue", True)]) as generate:
            result = list(ds.score_scenarios([scenario()], Path("fake.ckpt"), "chat", 1, 2, "cpu"))[0]
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(result["cases"][1]["generated"], result["cases"][1]["gold"])
        self.assertIsNot(result["cases"][1]["generated"], result["cases"][1]["gold"])

    def test_real_checkpoint_base_and_sft_chat(self):
        class TinyTokenizer:
            markers = {EOT: 256, IM_START: 257, IM_END: 258}

            def encode(self, text):
                ids = []
                while text:
                    marker = next((s for s in self.markers if text.startswith(s)), None)
                    if marker:
                        ids.append(self.markers[marker])
                        text = text[len(marker):]
                    else:
                        encoded = text[0].encode("utf-8")
                        ids.extend(encoded)
                        text = text[1:]
                return np.array(ids, dtype=np.int64)

            def decode(self, ids):
                inverse = {v: k.encode() for k, v in self.markers.items()}
                return b"".join(bytes([i]) if i < 256 else inverse[i] for i in ids)

        tok = TinyTokenizer()
        cfg = Config(vocab_size=259, eot_id=256, dim=16, head_dim=8, n_layers=1,
                     block_size=128, multiple_of=8, precision="32-true")
        net = Llama(cfg).eval()
        ckpt = {"hyper_parameters": {"cfg": asdict(cfg), "sft": asdict(SFTConfig(base_ckpt="unused"))},
                "state_dict": {f"net.{k}": v for k, v in net.state_dict().items()}, "callbacks": {}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.ckpt"
            torch.save(ckpt, path)
            model = load_scoring_model(path, torch.device("cpu"))
            self.assertEqual(next(model.net.parameters()).device.type, "cpu")
            with patch.object(evals, "load_tokenizer", return_value=tok), patch.object(ds, "load_tokenizer", return_value=tok):
                scorer = evals.Scorer(model, batch_tokens=256)
                scores, hits = scorer.score([scorer.encode("first:")], [scorer.encode(" yes")], "test")
                self.assertEqual(scores.shape, (1,))
                self.assertEqual(hits.shape, (1,))
                self.assertTrue(np.isfinite(scores[0]))
                result = list(ds.score_scenarios([scenario()], path, "base", 2, 2, "cpu"))[0]
                self.assertAlmostEqual(result["cases"][0]["fresh"]["logprobs"]["yes"], float(scores[0]), places=5)
                chat_case = scenario()
                chat_case["cases"] = chat_case["cases"][:1]
                result = list(ds.score_scenarios([chat_case], path, "chat", 2, 2, "cpu"))[0]
                self.assertIsInstance(result["cases"][0]["fresh"]["prediction"], str)
                self.assertIsInstance(result["cases"][0]["fresh"]["ended"], bool)
