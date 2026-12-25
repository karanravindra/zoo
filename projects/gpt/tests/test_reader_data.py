"""Small offline checks of reader partitioning and paired examples."""

import unittest
from types import SimpleNamespace

import numpy as np

from posttrain.reader_data import FIELDS, NAMES, encoded, prepare_reader, prompt, squad_case, synthetic


class Tokenizer:
    def encode(self, text):
        if text.startswith("<|") and text.endswith("|>"):
            return np.array([1])
        return np.array(list(text.encode()))


def fixture(prefix, titles, rows):
    result = []
    for title in range(titles):
        for i in range(rows):
            answer = f"answer{title}x{i}"
            context = f"An introductory sentence about {prefix}. The specific answer is {answer}. Another relevant sentence. A final sentence."
            result.append({"id": f"{prefix}-{title}-{i}", "title": f"{prefix}-{title}",
                           "context": context, "question": "What is the specific answer?",
                           "answers": {"text": [answer], "answer_start": [context.index(answer)]}})
    return result


class ReaderTests(unittest.TestCase):
    def test_synthetic_pairs_and_followups(self):
        for split in ("train", "dev", "test"):
            left = synthetic("swap", split, 23, 0, 0, 0)
            right = synthetic("swap", split, 23, 0, 0, 1)
            self.assertEqual(left["pair_id"], right["pair_id"])
            self.assertNotEqual(left["answers"], right["answers"])
            left_context, left_question = left["messages"][0]["content"].rsplit("\n\n", 1)
            right_context, right_question = right["messages"][0]["content"].rsplit("\n\n", 1)
            self.assertEqual(left_question, right_question)
            field = list(FIELDS)[23 % len(FIELDS)]
            self.assertEqual([s for s in left_context.split(". ") if field not in s],
                             [s for s in right_context.split(". ") if field not in s])
            for case in (left, right):
                self.assertIn(case["answers"][0], case["messages"][0]["content"])
                self.assertIn(left["answers"][0], case["messages"][0]["content"])
                self.assertIn(right["answers"][0], case["messages"][0]["content"])
            for i in range(3):
                case = synthetic("followup", split, i, 0, 0)
                self.assertEqual([m["role"] for m in case["messages"]], ["user", "assistant", "user"])
                self.assertIsNotNone(encoded(case, Tokenizer(), 512))

    def test_annotation_offsets_and_shortening(self):
        row = fixture("x", 1, 1)[0]
        row["answers"]["text"].append("final")
        row["answers"]["answer_start"].append(row["context"].index("final"))
        short = squad_case(row, "short", 0)
        self.assertIn(row["answers"]["text"][0], short["messages"][0]["content"])
        self.assertNotIn("final", short["answers"])
        row["answers"]["answer_start"] = [0, 0]
        self.assertIsNone(squad_case(row, "short", 0))

    def test_prompts_fields_and_changes(self):
        self.assertEqual(prompt("Text", "Question?", 0),
                         "Answer using a short span from the passage.\n\nText\n\nQuestion: Question?")
        self.assertEqual(prompt("Text", "Question?", 2), "Text\n\nQuestion?")
        self.assertFalse(set(NAMES["train"]) & set(NAMES["dev"]))
        self.assertFalse(set(NAMES["dev"]) & set(NAMES["test"]))
        self.assertFalse(set(NAMES["train"]) & set(NAMES["test"]))
        for split in NAMES:
            for i, field in enumerate(FIELDS):
                answerable = synthetic("swap", split, i, 0, 0)
                absent = synthetic("absent", split, i, 0, 0)
                self.assertIn(field, answerable["messages"][0]["content"])
                context, question = absent["messages"][0]["content"].rsplit("\n\n", 1)
                self.assertIn(field, question)
                self.assertNotIn(field, context)
                self.assertEqual(absent["answers"], ["Not stated"])
            changed = synthetic("followup", split, 0, 0, 0)
            self.assertNotEqual(changed["messages"][1]["content"], changed["answers"][0])
            self.assertIn(changed["answers"][0], changed["messages"][2]["content"])
        self.assertNotEqual(synthetic("followup", "train", 2, 0, 0)["messages"][-1]["content"],
                            synthetic("followup", "dev", 2, 0, 0)["messages"][-1]["content"])

    def test_small_deterministic_preparation(self):
        splits = {"train": fixture("train", 20, 10), "validation": fixture("validation", 8, 10)}
        cfg = SimpleNamespace(seed=1, train_examples=32, val_examples=10, max_length=512)
        first = prepare_reader(cfg, Tokenizer(), splits, rl_count=5, heldout_count=10)
        second = prepare_reader(cfg, Tokenizer(), splits, rl_count=5, heldout_count=10)
        self.assertEqual(first, second)
        self.assertEqual([len(first[k]) for k in ("train", "val", "dev_cases", "test_cases", "rl_cases")],
                         [32, 10, 10, 10, 5])
        for key in ("dev_cases", "test_cases", "rl_cases"):
            for case in first[key]:
                self.assertEqual(set(case) - {"pair_id"}, {"id", "task", "messages", "answers"})
                self.assertEqual(case["messages"][-1]["role"], "user")
            pairs = [c["pair_id"] for c in first[key] if "pair_id" in c]
            self.assertTrue(all(pairs.count(p) == 2 for p in pairs))
        dev_ids = {c["id"] for c in first["dev_cases"]}
        test_ids = {c["id"] for c in first["test_cases"]}
        self.assertFalse(dev_ids & test_ids)
        larger = prepare_reader(cfg, Tokenizer(), splits, rl_count=25, heldout_count=10)
        rl_titles = [c["id"].split("-")[1] for c in larger["rl_cases"]]
        self.assertGreater(sum(a != b for a, b in zip(rl_titles, rl_titles[1:])), 4)


if __name__ == "__main__":
    unittest.main()
