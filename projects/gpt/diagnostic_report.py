"""Aggregate scored diagnostic scenarios without running a model.

Rates weight observations equally; uncertainty clusters them by scenario.
"""

from collections import defaultdict
import math


_FOLLOWUP_TYPES = {
    "q1-e0-o0": "target_switch",
    "topic-switch": "new_topic",
    "current": "correction",
}


def _estimate(clusters):
    """Ratio of sums with a cluster-robust standard error."""
    n = sum(len(values) for values in clusters.values())
    k = len(clusters)
    if not n:
        return {"n": 0, "scenarios": 0, "mean": None, "se": None, "ci95": None, "low_n": True}
    mean = sum(sum(values) for values in clusters.values()) / n
    se = None
    if k > 1:
        variance = sum((sum(v) - mean * len(v)) ** 2 for v in clusters.values())
        se = math.sqrt(k / (k - 1) * variance) / n
    return {
        "n": n, "scenarios": k, "mean": mean, "se": se,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se] if se is not None else None,
        "low_n": k < 30,
    }


class _Group:
    def __init__(self):
        self.values = defaultdict(lambda: defaultdict(list))
        self.scenarios = 0
        self.cases = 0
        self.examples = []

    def add(self, metric, scenario, value):
        self.values[metric][scenario].append(float(value))

    def report(self):
        return {
            "scenarios": self.scenarios, "cases": self.cases,
            "metrics": {name: _estimate(v) for name, v in sorted(self.values.items())},
            "examples": self.examples,
        }


def _index(rows):
    indexed = {}
    for row in rows:
        sid = row["id"]
        if not isinstance(sid, str) or sid in indexed:
            raise ValueError(f"invalid or duplicate scenario id: {sid!r}")
        cases = row["cases"]
        ids = [case["id"] for case in cases]
        if any(not isinstance(cid, str) for cid in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"invalid or duplicate case id in {sid!r}")
        for case in cases:
            if case["answer"] not in case["candidates"]:
                raise ValueError(f"answer absent from candidates in {sid!r}/{case['id']!r}")
        for kind, a, b in row["pairs"]:
            if a not in ids or b not in ids:
                raise ValueError(f"unknown pair case in {sid!r}: {a!r}, {b!r}")
        indexed[sid] = row
    return indexed


def _identity(row):
    # Only case zero's position is meaningful: it supplies the first chat turn.
    return {
        "family": row["family"], "slices": row["slices"],
        "pairs": sorted(tuple(pair) for pair in row["pairs"]),
        "first_case": row["cases"][0]["id"] if row["cases"] else None,
        "cases": {case["id"]: {k: v for k, v in case.items()
                                if k not in ("fresh", "generated", "gold")}
                  for case in row["cases"]},
    }


def _add_scenario(group, row, reference):
    sid = row["id"]
    group.scenarios += 1
    group.cases += len(row["cases"])
    cases = {case["id"]: case for case in row["cases"]}
    refs = {case["id"]: case for case in reference["cases"]} if reference else {}
    first = row["cases"][0] if row["cases"] else None
    for case in row["cases"]:
        cid = case["id"]
        for mode in ("fresh", "generated", "gold"):
            if mode not in case:
                continue
            result = case[mode]
            prefix = mode + "/"
            group.add(prefix + "accuracy", sid, result["correct"])
            if "ended" in result:
                group.add(prefix + "ended", sid, result["ended"])
            prediction = result["prediction"]
            group.add(prefix + "error/outside_candidates", sid,
                      not result["correct"] and prediction not in case["candidates"])
            group.add(prefix + "error/wrong_candidate", sid,
                      not result["correct"] and prediction in case["candidates"])
            if "margin" in result and result["margin"] is not None:
                margin = float(result["margin"])
                if not math.isfinite(margin):
                    raise ValueError("margin must be finite")
                group.add(prefix + "margin", sid, margin)
            if reference is not None:
                if mode not in refs[cid]:
                    raise ValueError(f"reference missing {mode} for {sid}/{cid}")
                group.add(prefix + "accuracy_delta", sid,
                          int(result["correct"]) - int(refs[cid][mode]["correct"]))
            if not result["correct"] and len(group.examples) < 10:
                group.examples.append({"scenario_id": sid, "case_id": cid, "mode": mode,
                                       "prediction": prediction, "answer": case["answer"]})
        if "generated" in case and "gold" in case:
            group.add("followup/generated_minus_gold_accuracy", sid,
                      int(case["generated"]["correct"]) - int(case["gold"]["correct"]))
            group.add("followup/generated_matches_gold_prediction", sid,
                      case["generated"]["prediction"] == case["gold"]["prediction"])
        if first is not None and "followup" in case:
            for mode in ("generated", "gold"):
                if mode in case:
                    result = case[mode]
                    prediction = result["prediction"]
                    prior = first["fresh"]["prediction"] if mode == "generated" else first["answer"]
                    group.add("followup/" + mode + "/expected_repeat", sid,
                              prediction == case["answer"])
                    group.add("followup/" + mode + "/history_repeat", sid,
                              prediction == prior)
                    followup_type = _FOLLOWUP_TYPES.get(cid)
                    if followup_type is not None:
                        type_prefix = "followup/type/" + followup_type + "/" + mode + "/"
                        group.add(type_prefix + "accuracy", sid, result["correct"])
                        if not result["correct"]:
                            group.add(type_prefix + "copy_prior_among_incorrect", sid,
                                      prediction == prior)
                    group.add("followup/" + mode + "/history_repeat_when_prior_is_expected", sid,
                              prediction == prior and prior == case["answer"])
                    group.add("followup/" + mode + "/history_repeat_when_prior_is_not_expected", sid,
                              prediction == prior and prior != case["answer"])
                    group.add("followup/" + mode + "/both_turns_correct", sid,
                              first["fresh"]["correct"] and result["correct"])
                    if not first["fresh"]["correct"]:
                        group.add("followup/" + mode + "/recovery_after_wrong_setup", sid,
                                  result["correct"])
                    if mode == "generated" and not result["correct"]:
                        group.add("followup/generated/copy_actual_prior_among_incorrect", sid,
                                  prediction == first["fresh"]["prediction"])
                    if mode == "gold" and not result["correct"]:
                        group.add("followup/gold/copy_prior_among_incorrect", sid,
                                  prediction == prior)
                    group.add("followup/" + mode + "/stale_repeat", sid,
                              prediction == first["answer"])
                    if first["answer"] != case["answer"]:
                        group.add("followup/" + mode + "/stale_when_answer_changes", sid,
                                  prediction == first["answer"])
    for kind, a, b in row["pairs"]:
        ca, cb = cases[a], cases[b]
        ra, rb = ca["fresh"], cb["fresh"]
        prefix = "pair/" + kind + "/"
        group.add(prefix + "both_correct", sid, ra["correct"] and rb["correct"])
        if ca["answer"] != cb["answer"]:
            group.add(prefix + "unchanged_when_answer_changes", sid,
                      ra["prediction"] == rb["prediction"])
        else:
            group.add(prefix + "invariant_both_correct", sid, ra["correct"] and rb["correct"])
            group.add(prefix + "invariant_prediction_unchanged", sid,
                      ra["prediction"] == rb["prediction"])
        if reference is not None:
            r = refs[a]["fresh"], refs[b]["fresh"]
            group.add(prefix + "both_correct_delta", sid,
                      int(ra["correct"] and rb["correct"]) - int(r[0]["correct"] and r[1]["correct"]))


def summarize(rows, reference=None):
    """Summarize scored scenarios; reference results are matched by immutable IDs."""
    data = _index(rows)
    ref = _index(reference) if reference is not None else None
    if ref is not None:
        if data.keys() != ref.keys():
            raise ValueError("reference scenario IDs differ")
        for sid, row in data.items():
            if _identity(row) != _identity(ref[sid]):
                raise ValueError(f"reference scenario contents differ: {sid}")
            others = {case["id"]: case for case in ref[sid]["cases"]}
            for case in row["cases"]:
                other = others[case["id"]]
                if {k for k in ("fresh", "generated", "gold") if k in case} != {
                    k for k in ("fresh", "generated", "gold") if k in other
                }:
                    raise ValueError(f"reference result modes differ: {sid}/{case['id']}")
    overall = _Group()
    families = defaultdict(_Group)
    slices = defaultdict(lambda: defaultdict(_Group))
    for sid, row in data.items():
        groups = [overall, families[row["family"]]]
        groups.extend(slices[key][value] for key, value in row["slices"].items())
        for group in groups:
            _add_scenario(group, row, ref[sid] if ref is not None else None)
    return {
        "overall": overall.report(),
        "families": {k: v.report() for k, v in sorted(families.items())},
        "slices": {k: {value: g.report() for value, g in sorted(groups.items())}
                   for k, groups in sorted(slices.items())},
        "has_reference": ref is not None,
        "caveats": [
            "Rates weight cases or pairs equally; uncertainty clusters by scenario.",
            "Normal 95% intervals are approximate and are not clipped; fewer than 30 scenarios is low n.",
            "Scenarios may share templates and are not necessarily independent; intervals can be optimistic.",
            "Margins are supplied answer-versus-alternative log-odds margins, not recomputed from logprobs.",
            "History repeats compare generated follow-ups with the actual first fresh prediction and gold follow-ups with the first answer.",
            "Stale repeats separately use the first case's answer; expected means the follow-up answer. They can overlap.",
            "Both-turn correctness and recovery use the first fresh result, including for gold-history follow-ups; recovery is conditional on a wrong first result.",
            "History-repeat prior-is-expected metrics are fractions of all follow-ups, not conditional rates.",
            "Follow-up types map q1-e0-o0 to target_switch, topic-switch to new_topic, and current to correction; copy-prior rates are conditional on incorrect follow-ups.",
            "Error types are fractions of all scored results, not conditional on errors.",
        ],
    }


def markdown(summary):
    """Render a JSON-serializable summary as a readable Markdown report."""
    lines = ["# Diagnostic report", ""]

    def section(title, group):
        lines.extend([f"## {title}", "", f"Scenarios: {group['scenarios']}; cases: {group['cases']}.", "",
                      "| Metric | Mean | n | Scenarios | SE | 95% CI | Low n |",
                      "| --- | ---: | ---: | ---: | ---: | --- | --- |"])
        for name, item in group["metrics"].items():
            fmt = lambda x: "—" if x is None else f"{x:.4f}"
            ci = item["ci95"]
            interval = "—" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"
            safe_name = name.replace("|", "\\|")
            lines.append(f"| {safe_name} | {fmt(item['mean'])} | {item['n']} | "
                         f"{item['scenarios']} | {fmt(item['se'])} | {interval} | "
                         f"{'yes' if item['low_n'] else 'no'} |")
        if group["examples"]:
            lines.extend(["", "Examples (up to 10 errors):"])
            for example in group["examples"]:
                lines.append(f"- `{example['scenario_id']}/{example['case_id']}` ({example['mode']}): "
                             f"predicted {example['prediction']!r}; expected {example['answer']!r}")
        lines.append("")

    section("Overall", summary["overall"])
    for name, group in summary["families"].items():
        section("Family: " + name, group)
    for name, values in summary["slices"].items():
        for value, group in values.items():
            section(f"Slice: {name} = {value}", group)
    lines.extend(["## Caveats", ""] + ["- " + caveat for caveat in summary["caveats"]])
    return "\n".join(lines) + "\n"
