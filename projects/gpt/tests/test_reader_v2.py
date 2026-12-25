"""Offline unit checks for the reader-v2 selection rules."""

import unittest
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from posttrain.reader_v2 import editing_ok, norm, prepare_reader_v2, summary_ok, synthetic_v2, user_keys
from posttrain.sft_data import encode_conversation


class ChatTokenizer:
    def encode(self, text):
        if text == "<|endoftext|>":
            return np.array([1000])
        text = text.replace("<|im_start|>", "\x01").replace("<|im_end|>", "\x02")
        return np.array([ord(c) for c in text])

    def decode(self, ids):
        return "".join(chr(i) for i in ids).encode()


class ReaderV2Tests(unittest.TestCase):
    def test_synthetic_corrections_and_absence(self):
        for i in range(100):
            correction = synthetic_v2("correction", i)
            self.assertEqual([m["role"] for m in correction], ["user", "assistant", "user", "assistant"])
            self.assertNotEqual(correction[1]["content"], correction[3]["content"])
            self.assertIn(correction[3]["content"], correction[2]["content"])
            absent = synthetic_v2("absent", i)
            self.assertEqual(absent[-1]["content"], "Not stated")
            self.assertNotEqual(norm(absent[0]["content"]), norm(synthetic_v2("absent", i + 1)[0]["content"]))

    def test_matched_absence_and_correction_templates(self):
        templates = Counter()
        for i in range(8000):
            positive = synthetic_v2("correction", i)
            negative = synthetic_v2("absent", i)
            pos_context, pos_question = positive[0]["content"].split("\n\n")
            neg_context, neg_question = negative[0]["content"].split("\n\n")
            self.assertEqual(pos_question, neg_question)
            pos_facts = pos_context.split("; ")
            neg_facts = neg_context.split("; ")
            self.assertEqual(len(pos_facts), 3)
            self.assertEqual(pos_facts[:2], neg_facts[:2])
            self.assertEqual(neg_facts[2], "note is archived.")
            self.assertIn(positive[1]["content"], pos_facts[2])
            self.assertNotIn(positive[1]["content"], neg_context)
            self.assertIn(f"item {i:05d}", positive[2]["content"])
            follow = positive[2]["content"]
            template = next(k for k, fragment in enumerate(
                ("was wrong;", "replace ", "Correction for", "Actually, use")) if fragment in follow)
            templates[template] += 1
        self.assertEqual(set(templates), {0, 1, 2, 3})
        self.assertGreater(min(templates.values()), 1500)

    def test_editing_filter(self):
        def messages(user, answer):
            return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        self.assertTrue(editing_ok(messages("Rewrite: I have 3 cats", "I have three cats.")))
        self.assertFalse(editing_ok(messages("Rewrite: I have cats", "I have cats.\n\nI made a few changes.")))
        self.assertFalse(editing_ok(messages("Rewrite: I have cats", "I have 3 cats.")))
        self.assertTrue(editing_ok(messages("Rewrite: I have 3 cats", "I have 3 cats.")))

    def test_summary_fidelity_heuristics(self):
        def messages(instruction, source, answer):
            return [{"role": "system", "content": instruction}, {"role": "user", "content": source},
                    {"role": "assistant", "content": answer}]
        instruction = "Summarize without using second or third person pronouns."
        self.assertTrue(summary_ok(messages(instruction, "Police investigated a murder near a lake.",
                                            "Police investigated the murder near the lake.")))
        self.assertFalse(summary_ok(messages(instruction, "Police investigated a murder near a lake.",
                                             "They investigated the murder near the lake.")))
        self.assertFalse(summary_ok(messages(instruction, "Police investigated a murder near a lake.",
                                             "Fingerprint analysis project findings revealed unexpected laboratory patterns.")))
        self.assertTrue(summary_ok(messages("Summarize.", "Police investigated a murder near a lake.",
                                            "They investigated the murder near the lake.")))

    def test_user_extraction_ignores_different_systems(self):
        # Exercise extraction with an unambiguous character-level fake tokenizer.
        tok = ChatTokenizer()
        keys = []
        for system in ("Be concise.", "Be detailed."):
            messages = [{"role": "system", "content": system}, {"role": "user", "content": " SAME   Input "},
                        {"role": "assistant", "content": "Answer"}]
            ids, _ = encode_conversation(tok, messages)
            keys.append(user_keys(ids, tok))
        self.assertEqual(keys, [["same input"], ["same input"]])

    def test_seed_panels_and_source_overlap(self):
        tok = ChatTokenizer()
        def conversation(user, system="system"):
            return [{"role": "system", "content": system}, {"role": "user", "content": user},
                    {"role": "assistant", "content": "A concise answer"}]
        seed_item = encode_conversation(tok, conversation("seed prompt"))
        case = {"messages": [{"role": "user", "content": "held out prompt"}], "answers": ["yes"]}
        base = dict(mix="reader-v1", tokenizer="base", vocab_size=16384, max_length=512, seed=0,
                    train=[seed_item] * 64000, val=[seed_item] * 512, val_sources={}, train_stats={},
                    dev_cases=[case], test_cases=[case], rl_cases=[case], provenance={"seed": True}, revisions={})
        class Rows(list):
            def shuffle(self, seed):
                return self
        def load(dataset, *args, **kwargs):
            source = args[0] if args else "short"
            prompts = {"smol-rewrite": ["shared edit"], "smol-summarize": ["shared edit", "summary"],
                       "short": ["held out prompt", "short instruction"]}[source]
            return Rows([{"messages": conversation(p, source), "source": "smol-contraints"} for p in prompts])
        cfg = SimpleNamespace(tokenizer="base", vocab_size=16384, max_length=512, seed=0,
                              val_examples=512, train_examples=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.json"
            path.write_text(json.dumps(base))
            result = prepare_reader_v2(cfg, tok, path, quotas=dict.fromkeys(
                ("correction", "absent", "smol-rewrite", "smol-summarize", "short-instructions"), 1), load=load)
        self.assertEqual(len(result["train"]), 64005)
        for key in ("val", "dev_cases", "test_cases", "rl_cases"):
            self.assertEqual(result[key], base[key] if key != "val" else json.loads(json.dumps(base[key])))
        self.assertEqual(result["provenance"]["rejected"]["smol-summarize/overlap"], 1)
        self.assertEqual(result["provenance"]["rejected"]["short-instructions/overlap"], 1)


if __name__ == "__main__":
    unittest.main()
