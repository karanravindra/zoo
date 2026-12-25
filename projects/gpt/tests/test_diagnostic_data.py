"""Offline checks for the development-only synthetic diagnostic data."""

import copy
import unittest
from collections import Counter

from evaluation.diagnostic_data import DOMAINS, FAMILIES, TIERS, scenarios, validate_scenario


class DiagnosticDataTests(unittest.TestCase):
    def test_determinism_schema_and_ids(self):
        first = list(scenarios("smoke", 7))
        self.assertEqual(first, list(scenarios("smoke", 7)))
        self.assertNotEqual(first, list(scenarios("smoke", 8)))
        self.assertEqual(len({s["id"] for s in first}), len(first))
        self.assertEqual(Counter(s["family"] for s in first), {f: TIERS["smoke"] for f in FAMILIES})
        for scenario in first:
            validate_scenario(scenario)
            self.assertEqual(scenario["slices"]["partition"], "development")

    def test_full_primary_retrieval_count_and_balance(self):
        count = Counter()
        domains = Counter()
        for scenario in scenarios("full", 1):
            count[scenario["family"]] += 1
            if scenario["family"] == "retrieval":
                domains[scenario["slices"]["domain"]] += 1
                self.assertEqual(len(scenario["cases"]), 9)
        self.assertTrue(all(count[f] >= 2048 for f in FAMILIES))
        self.assertEqual(len(set(domains.values())), 1)

    def test_factorial_metamorphic_properties(self):
        for scenario in scenarios("smoke", 0):
            if scenario["family"] != "retrieval":
                continue
            cases = {c["id"]: c for c in scenario["cases"]}
            for kind, left, right in scenario["pairs"]:
                a, b = cases[left], cases[right]
                if kind == "question":
                    self.assertEqual(a["context"], b["context"])
                    self.assertNotEqual(a["answer"], b["answer"])
                elif kind == "evidence":
                    self.assertEqual(a["question"], b["question"])
                    self.assertNotEqual(a["answer"], b["answer"])
                else:
                    self.assertEqual(a["question"], b["question"])
                    self.assertEqual(a["answer"], b["answer"])
                    self.assertNotEqual(a["context"], b["context"])

    def test_family_contracts(self):
        for scenario in scenarios("smoke", 3):
            cases = scenario["cases"]
            if scenario["family"] == "update":
                self.assertNotEqual(cases[0]["answer"], cases[1]["answer"])
                self.assertIn(cases[1]["answer"], cases[1]["followup"])
                self.assertIn(cases[1]["answer"], cases[1]["context"])
            elif scenario["family"] == "absence":
                self.assertEqual(cases[1]["answer"], "Not stated")
                self.assertNotIn(cases[0]["answer"], cases[1]["context"])
            elif scenario["family"] == "distractor":
                self.assertEqual(cases[0]["answer"], cases[1]["answer"])
            elif scenario["family"] == "multi_hop":
                self.assertNotEqual(cases[0]["answer"], cases[1]["answer"])
                self.assertEqual(cases[0]["question"], cases[1]["question"])
            elif scenario["family"] == "counterfactual":
                self.assertNotEqual(cases[0]["answer"], cases[1]["answer"])

    def test_candidate_positions_are_balanced(self):
        counts = {}
        for scenario in scenarios("quick", 0):
            for case in scenario["cases"]:
                key = (scenario["family"], case["id"])
                counts.setdefault(key, Counter())[case["candidates"].index(case["answer"])] += 1
        for positions in counts.values():
            self.assertLessEqual(max(positions.values()) - min(positions.values()), 1)

    def test_domains_and_followups(self):
        seen = set()
        for scenario in scenarios("quick", 3):
            if scenario["family"] != "retrieval":
                continue
            domain = scenario["slices"]["domain"]
            seen.add(domain)
            obj, field, _ = DOMAINS[domain]
            cases = {c["id"]: c for c in scenario["cases"]}
            self.assertIn(obj, cases["q0-e0-o0"]["context"])
            self.assertIn(field, cases["q0-e0-o0"]["question"])
            self.assertIn("followup", cases["q1-e0-o0"])
            self.assertIn(cases["topic-switch"]["answer"], cases["topic-switch"]["followup"])
            self.assertNotEqual(cases["q0-e0-o0"]["answer"], cases["q1-e0-o0"]["answer"])
        self.assertEqual(seen, set(DOMAINS))

    def test_distances_and_position_balance_per_domain(self):
        lengths, positions = {}, {}
        for scenario in scenarios("full", 0):
            if scenario["family"] == "retrieval":
                distance = scenario["slices"]["distance"]
                lengths.setdefault(distance, []).append(len(scenario["cases"][0]["prompt"].encode()))
            if scenario["family"] == "distractor":
                domain = scenario["slices"]["domain"]
                positions.setdefault(domain, Counter())[scenario["slices"]["target_position"]] += 1
        self.assertLess(max(lengths["short"]), min(lengths["medium"]))
        self.assertLess(max(lengths["medium"]), min(lengths["long"]))
        self.assertGreater(min(lengths["long"]), 4000)
        for counts in positions.values():
            self.assertEqual(counts["first"], counts["last"])

    def test_style_and_position_are_independent(self):
        cells = Counter()
        topics = set()
        for scenario in scenarios("quick", 0):
            if scenario["family"] == "distractor":
                cells[(scenario["slices"]["phrasing"], scenario["slices"]["target_position"])] += 1
            elif scenario["family"] == "retrieval":
                topic = scenario["cases"][-1]
                topics.add(topic["context"])
                self.assertIn(scenario["id"].split(":")[1], topic["question"])
        self.assertEqual(len(cells), 4)
        self.assertGreater(len(topics), 11)

    def test_local_tokenizer_sample_context_budget(self):
        from data import tokenizer_dir
        path = tokenizer_dir("base") / "tokenizer-16384.json"
        if not path.is_file():
            self.skipTest("local base-16384 tokenizer is unavailable")
        import gigatoken as gt
        from posttrain.sft_data import chat_prompt

        tok = gt.Tokenizer(path)
        lengths = []
        for scenario in scenarios("quick", 0):
            if scenario["family"] != "retrieval" or scenario["slices"]["distance"] != "long":
                continue
            setup, target = scenario["cases"][0], scenario["cases"][4]
            self.assertEqual(target["id"], "q1-e0-o0")
            self.assertEqual(len(setup["context"].split(". ")), len(set(setup["context"].split(". "))))
            base_length = len(tok.encode(setup["prompt"]))
            chat_length = len(chat_prompt(tok, [
                {"role": "user", "content": setup["context"] + "\n\n" + setup["question"]},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": target["followup"]},
            ]))
            self.assertGreater(base_length, 1024)
            self.assertLessEqual(chat_length + 2 * 96, 2048)
            lengths.append((base_length, chat_length))
        self.assertTrue(lengths)
        print(f"local base-16384 long sample: base {min(x for x, _ in lengths)}–{max(x for x, _ in lengths)} tokens; "
              f"two-turn chat overhead-only {min(y for _, y in lengths)}–{max(y for _, y in lengths)} tokens")

    def test_multihop_assignment_direction_and_evidence_swap(self):
        for scenario in scenarios("quick", 9):
            if scenario["family"] != "multi_hop":
                continue
            a, b = scenario["cases"]
            self.assertEqual(a["question"], b["question"])
            self.assertNotEqual(a["answer"], b["answer"])
            self.assertIn("is assigned to help", a["context"])
            self.assertIn("person assigned to help", a["question"])
            self.assertIn(a["answer"], a["context"])
            self.assertIn(b["answer"], b["context"])
            self.assertEqual(scenario["pairs"], [["evidence", "assigned-b", "assigned-c"]])

    def test_validation_rejects_bad_data(self):
        scenario = next(scenarios("smoke", 0))
        for mutate in (
            lambda s: s["cases"][1].update(id=s["cases"][0]["id"]),
            lambda s: s["cases"][0].update(answer="not a candidate"),
            lambda s: s["cases"][0].update(prompt="broken"),
            lambda s: s["pairs"].append(["order", "missing", s["cases"][0]["id"]]),
            lambda s: s["cases"][0].update(followup="not allowed on setup"),
        ):
            bad = copy.deepcopy(scenario)
            mutate(bad)
            with self.assertRaises(ValueError):
                validate_scenario(bad)
        with self.assertRaises(ValueError):
            list(scenarios("test", 0))


if __name__ == "__main__":
    unittest.main()
