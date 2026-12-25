import copy
import json
import unittest

from evaluation.diagnostic_report import markdown, summarize


def result(prediction, correct, margin=1.0):
    return {"prediction": prediction, "correct": correct, "ended": True,
            "margin": margin, "logprobs": {}}


def scenario(sid):
    a = {"id": "a", "context": "one", "question": "?", "answer": "x",
         "candidates": ["x", "y"], "prompt": "one?", "fresh": result("x", True)}
    b = {"id": "b", "context": "two", "question": "?", "answer": "y",
         "candidates": ["x", "y"], "prompt": "two?", "followup": "two?",
         "fresh": result("x", False), "generated": result("x", False),
         "gold": result("y", True)}
    return {"id": sid, "family": "f", "slices": {"size": "small"},
            "cases": [a, b], "pairs": [["change", "a", "b"]]}


class ReportTest(unittest.TestCase):
    def test_report_and_reference(self):
        rows = [scenario("1"), scenario("2")]
        ref = copy.deepcopy(rows)
        ref[0]["cases"][1]["fresh"] = result("y", True)
        report = summarize(iter(rows), iter(ref))
        metrics = report["overall"]["metrics"]
        self.assertEqual(metrics["fresh/accuracy"]["mean"], 0.5)
        self.assertEqual(metrics["fresh/accuracy"]["n"], 4)
        self.assertEqual(metrics["fresh/accuracy_delta"]["mean"], -0.25)
        self.assertEqual(metrics["pair/change/unchanged_when_answer_changes"]["mean"], 1)
        self.assertEqual(metrics["followup/generated/stale_when_answer_changes"]["mean"], 1)
        self.assertEqual(metrics["followup/generated_minus_gold_accuracy"]["mean"], -1)
        self.assertEqual(metrics["fresh/accuracy"]["scenarios"], 2)
        self.assertEqual(report["slices"]["size"]["small"]["cases"], 4)
        json.dumps(report, allow_nan=False)
        self.assertIn("share templates", markdown(report).lower())

    def test_validation_and_empty(self):
        row = scenario("1")
        other = copy.deepcopy(row)
        other["cases"][0]["prompt"] = "changed"
        with self.assertRaises(ValueError):
            summarize([row], [other])
        with self.assertRaises(ValueError):
            summarize([row, row])
        self.assertEqual(summarize([])["overall"]["scenarios"], 0)

    def test_wrong_setup_history_and_recovery(self):
        correct_repeat = scenario("correct-repeat")
        first, followup = correct_repeat["cases"]
        first["fresh"] = result("y", False)
        followup["generated"] = result("y", True)
        followup["gold"] = result("x", False)
        incorrect_repeat = scenario("incorrect-repeat")
        first, followup = incorrect_repeat["cases"]
        first["fresh"] = result("z", False)
        followup["generated"] = result("z", False)
        followup["gold"] = result("y", True)
        metrics = summarize([correct_repeat, incorrect_repeat])["overall"]["metrics"]
        self.assertEqual(metrics["followup/generated/history_repeat"]["mean"], 1)
        self.assertEqual(metrics["followup/generated/history_repeat_when_prior_is_expected"]["mean"], 0.5)
        self.assertEqual(metrics["followup/generated/history_repeat_when_prior_is_not_expected"]["mean"], 0.5)
        self.assertEqual(metrics["followup/generated/copy_actual_prior_among_incorrect"]["mean"], 1)
        self.assertEqual(metrics["followup/generated/copy_actual_prior_among_incorrect"]["n"], 1)
        self.assertEqual(metrics["followup/generated/recovery_after_wrong_setup"]["mean"], 0.5)
        self.assertEqual(metrics["followup/generated/both_turns_correct"]["mean"], 0)
        self.assertEqual(metrics["followup/generated/stale_repeat"]["mean"], 0)
        self.assertEqual(metrics["followup/gold/history_repeat"]["mean"], 0.5)

    def test_base_schema_with_reference(self):
        row = scenario("base")
        for case in row["cases"]:
            case.pop("followup", None)
            case.pop("generated", None)
            case.pop("gold", None)
            case["fresh"] = {"prediction": case["answer"], "correct": True,
                             "margin": 0.0, "logprobs": {"x": -1.0, "y": -1.0},
                             "tied": True}
        reference = copy.deepcopy(row)
        report = summarize([row], [reference])
        metrics = report["overall"]["metrics"]
        self.assertEqual(metrics["fresh/accuracy"]["mean"], 1)
        self.assertEqual(metrics["fresh/accuracy_delta"]["mean"], 0)
        self.assertEqual(metrics["fresh/margin"]["mean"], 0)
        self.assertNotIn("fresh/ended", metrics)
        self.assertFalse(any(key.startswith(("generated/", "gold/", "followup/"))
                             for key in metrics))
        text = markdown(report)
        self.assertIn("fresh/accuracy_delta", text)
        self.assertNotIn("fresh/ended", text)

    def test_followup_types_and_error_denominators(self):
        rows = []
        for sid, cid, generated, gold in [
            ("target", "q1-e0-o0", result("x", False), result("y", True)),
            ("topic", "topic-switch", result("y", True), result("x", False)),
            ("correction", "current", result("z", False), result("z", False)),
        ]:
            row = scenario(sid)
            row["cases"][1]["id"] = cid
            row["cases"][1]["generated"] = generated
            row["cases"][1]["gold"] = gold
            row["pairs"] = [["change", "a", cid]]
            rows.append(row)
        report = summarize(rows)
        metrics = report["overall"]["metrics"]
        self.assertEqual(metrics["followup/type/target_switch/generated/accuracy"]["mean"], 0)
        self.assertEqual(metrics["followup/type/target_switch/generated/copy_prior_among_incorrect"]["mean"], 1)
        self.assertEqual(metrics["followup/type/new_topic/generated/accuracy"]["mean"], 1)
        self.assertNotIn("followup/type/new_topic/generated/copy_prior_among_incorrect", metrics)
        self.assertEqual(metrics["followup/type/new_topic/gold/copy_prior_among_incorrect"]["mean"], 1)
        self.assertEqual(metrics["followup/type/correction/gold/copy_prior_among_incorrect"]["mean"], 0)
        self.assertEqual(metrics["followup/gold/copy_prior_among_incorrect"]["n"], 2)
        self.assertIn("followup/type/correction/gold/accuracy", markdown(report))


if __name__ == "__main__":
    unittest.main()
