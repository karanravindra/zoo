"""Deterministic synthetic development diagnostics, not a final test.

Controlled templates are not representative of natural language, and no claim is
made about pretraining contamination. Cases within a scenario are dependent.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from itertools import product


TIERS = {"smoke": 32, "quick": 256, "full": 2304}
FAMILIES = ("retrieval", "update", "distractor", "absence", "multi_hop", "counterfactual")
NAMES = ("Maya", "Jonah", "Priya", "Felix", "Nora", "Omar", "Clara", "Hugo",
         "Leila", "Tomas", "Anika", "Rafael", "Iris", "Evan", "Sofia", "Ben")
DOMAINS = {
    "garden": ("garden bed", "flower", ("iris", "daisy", "poppy", "tulip", "lily", "aster")),
    "kitchen": ("lunch order", "fruit", ("apple", "pear", "plum", "peach", "mango", "melon")),
    "travel": ("train trip", "duration", ("8 minutes", "12 minutes", "15 minutes", "20 minutes", "25 minutes", "30 minutes")),
    "workshop": ("wood order", "length", ("2 meters", "3 meters", "4 meters", "5 meters", "6 meters", "7 meters")),
    "library": ("library loan", "return day", ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")),
    "parcel": ("parcel", "tracking code", ("PX-41", "PX-53", "PX-67", "PX-79", "PX-82", "PX-96")),
}
_TIMES = ("Before sunrise", "After breakfast", "During the morning", "Near midday",
          "In the afternoon", "Before closing")
_PLACES = ("the hallway", "the lobby", "the courtyard", "the reading room",
           "the entrance", "the upper landing")
_ACTIONS = ("a caretaker checked the windows and swept the floor",
            "a visitor looked around quietly and waited by the door",
            "a worker arranged blank papers and cleaned the table")


def _filler(count: int, seed: int, i: int) -> str:
    # Sample without replacement: no repeated paragraph or sentence. Nothing in
    # this neutral prose refers to the entities or fields of the record.
    sentences = [f"{time}, {action} near {place}."
                 for time, place, action in product(_TIMES, _PLACES, _ACTIONS)]
    random.Random(f"diagnostic-filler:{seed}:{i}").shuffle(sentences)
    return " ".join(sentences[:count])


def _case(cid: str, context: str, question: str, answer: str,
          candidates: list[str], *, followup: str | None = None) -> dict:
    result = {"id": cid, "context": context, "question": question, "answer": answer,
              "candidates": list(candidates), "prompt": f"{context}\n\n{question}\nAnswer:"}
    if followup is not None:
        result["followup"] = followup
    return result


def _world(seed: int, family: str, i: int):
    rng = random.Random(f"diagnostic-v2:{seed}:{family}:{i}")
    # Domain and target/ordering cycles are deliberately not the same cycle.
    domain = tuple(DOMAINS)[i % len(DOMAINS)]
    obj, field, pool = DOMAINS[domain]
    names = rng.sample(NAMES, 3)
    values = rng.sample(pool, 4)
    return domain, obj, field, names, values


def _fact(name: str, obj: str, field: str, value: str, style: int) -> str:
    return (f"{name}'s {obj} has {field} {value}."
            if style % 2 == 0 else f"For {name}, the {field} of the {obj} is {value}.")


def _question(name: str, obj: str, field: str, style: int) -> str:
    return (f"What is the {field} of {name}'s {obj}?"
            if style % 2 == 0 else f"Give the {field} recorded for {name}'s {obj}.")


def _scenario(family: str, i: int, domain: str, cases: list[dict], pairs: list[list[str]],
              **slices: str) -> dict:
    # Independently rotate candidates so each case's gold position is balanced.
    for case in cases:
        options = case["candidates"]
        shift = (options.index(case["answer"]) - i) % len(options)
        case["candidates"] = options[shift:] + options[:shift]
    return {"id": f"{family}:{i:05d}", "family": family,
            "slices": {"domain": domain, "partition": "development", **slices},
            "cases": cases, "pairs": pairs}


def _retrieval(seed: int, i: int) -> dict:
    domain, obj, field, names, values = _world(seed, "retrieval", i)
    style = (i // 6) % 2
    distance_index = (i // 12) % 3
    distance = ("short", "medium", "long")[distance_index]
    filler = _filler((0, 8, 72)[distance_index], seed, i)
    cases, pairs = [], []
    for q in range(2):
        for swap in range(2):
            for order in range(2):
                assigned = [values[swap], values[1 - swap]]
                facts = [_fact(names[j], obj, field, assigned[j], style) for j in range(2)]
                if order:
                    facts.reverse()
                context = f"Record {i:05d}. {' '.join(facts)} {filler}".strip()
                cid = f"q{q}-e{swap}-o{order}"
                followup = (f"And what is the {field} of {names[1]}'s {obj}?"
                            if cid == "q1-e0-o0" else None)
                cases.append(_case(cid, context, _question(names[q], obj, field, style),
                                   assigned[q], values[:2], followup=followup))
                if q == 0:
                    pairs.append(["question", cid, f"q1-e{swap}-o{order}"])
                if swap == 0:
                    pairs.append(["evidence", cid, f"q{q}-e1-o{order}"])
                if order == 0:
                    pairs.append(["order", cid, f"q{q}-e{swap}-o1"])
    # This follow-up introduces its own unrelated evidence, so it remains
    # answerable even after an incorrect or non-ending setup answer.
    topic = f"Weather note {i:05d} says the afternoon temperature is {10 + i % 11} degrees."
    answer = f"{10 + i % 11} degrees"
    topic_question = f"What is the afternoon temperature in weather note {i:05d}?"
    cases.append(_case("topic-switch", topic, topic_question, answer,
                       [answer, f"{21 + i % 11} degrees"],
                       followup=f"New topic. {topic} {topic_question}"))
    return _scenario("retrieval", i, domain, cases, pairs, distance=distance,
                     phrasing=str(style), target_order="both")


def _other(seed: int, family: str, i: int) -> dict:
    domain, obj, field, names, v = _world(seed, family, i)
    a, b, c = names
    style = (i // 6) % 2
    target_last = (i // 12) % 2
    initial = _fact(a, obj, field, v[0], style)
    other = _fact(b, obj, field, v[1], style)
    question = _question(a, obj, field, style)
    if family == "update":
        update = (f"Correction: {a}'s {obj} now has {field} {v[2]}, not {v[0]}."
                  if style == 0 else f"The earlier entry was wrong. For {a}, use {v[2]} as the {field}.")
        follow = f"{update} {_question(a, obj, field, style)}"
        cases = [_case("initial", initial, question, v[0], [v[0], v[2]]),
                 _case("current", f"{initial} {update}", question, v[2], [v[0], v[2]], followup=follow)]
        pairs = [["update", "initial", "current"]]
    elif family == "distractor":
        noise = f"{other} {_fact(c, obj, field, v[2], 1 - style)}"
        context = f"{noise} {initial}" if target_last else f"{initial} {noise}"
        cases = [_case("clean", initial, question, v[0], v[:3]),
                 _case("distracted", context, question, v[0], v[:3])]
        pairs = [["distractor", "clean", "distracted"]]
    elif family == "absence":
        common = f"{other} {a}'s {obj} is registered and ready."
        present = f"{common} {initial}" if target_last else f"{initial} {common}"
        q = question + " If the information is missing, answer Not stated."
        candidates = [v[0], v[1], "Not stated"]
        cases = [_case("present", present, q, v[0], candidates),
                 _case("absent", common, q, "Not stated", candidates)]
        pairs = [["presence", "present", "absent"]]
    elif family == "multi_hop":
        # The query follows the assignment from a to the assigned person, then
        # retrieves that person's field. The paired intervention switches b/c.
        facts = [_fact(b, obj, field, v[0], style), _fact(c, obj, field, v[1], 1 - style)]
        if target_last:
            facts.reverse()
        question = f"What is the {field} of the {obj} belonging to the person assigned to help {a}?"
        cases = []
        for cid, assigned, answer in (("assigned-b", b, v[0]), ("assigned-c", c, v[1])):
            assignment = f"{assigned} is assigned to help {a}."
            context = f"{assignment} {' '.join(facts)}" if style == 0 else f"{' '.join(facts)} {assignment}"
            cases.append(_case(cid, context, question, answer, v[:2]))
        pairs = [["evidence", "assigned-b", "assigned-c"]]
    elif family == "counterfactual":
        context = (f"Normally, {initial} In an imagined record, "
                   f"{_fact(a, obj, field, v[1], 1 - style)}")
        cases = [_case("default", context, f"Normally, {_question(a, obj, field, style)}", v[0], v[:2]),
                 _case("imagined", context, f"In the imagined record, {_question(a, obj, field, style)}",
                       v[1], v[:2])]
        pairs = [["world", "default", "imagined"]]
    else:
        raise ValueError(f"Unknown family: {family}")
    # A unique textual record identifier makes complete latent worlds distinct.
    for case in cases:
        case["context"] = f"Record {i:05d}. {case['context']}"
        case["prompt"] = f'{case["context"]}\n\n{case["question"]}\nAnswer:'
    return _scenario(family, i, domain, cases, pairs, phrasing=str(style),
                     target_position="last" if target_last else "first")


def validate_scenario(scenario: dict) -> None:
    """Validate schema and references; semantic correctness needs separate QA."""
    if not isinstance(scenario, dict) or not isinstance(scenario.get("id"), str) or not scenario["id"]:
        raise ValueError("Scenario needs a nonempty id")
    if scenario.get("family") not in FAMILIES:
        raise ValueError("Unknown scenario family")
    slices = scenario.get("slices")
    if not isinstance(slices, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in slices.items()):
        raise ValueError("Slices must map strings to strings")
    cases = scenario.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Scenario needs cases")
    ids = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or any(not isinstance(case.get(k), str) or not case[k]
                                             for k in ("id", "context", "question", "answer", "prompt")):
            raise ValueError("Case needs nonempty string fields")
        if case["id"] in ids:
            raise ValueError("Duplicate case id")
        ids.add(case["id"])
        candidates = case.get("candidates")
        if (not isinstance(candidates, list) or len(candidates) < 2
                or any(not isinstance(c, str) or not c for c in candidates)
                or len(set(candidates)) != len(candidates) or case["answer"] not in candidates):
            raise ValueError("Invalid candidates")
        if case["prompt"] != f'{case["context"]}\n\n{case["question"]}\nAnswer:':
            raise ValueError("Prompt does not match standalone context and question")
        if "followup" in case and (index == 0 or not isinstance(case["followup"], str) or not case["followup"]):
            raise ValueError("Invalid followup")
    pairs = scenario.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("Pairs must be a list")
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 3 or not all(isinstance(x, str) and x for x in pair)
                or pair[1] not in ids or pair[2] not in ids or pair[1] == pair[2]):
            raise ValueError("Invalid pair")


def scenarios(tier: str, seed: int) -> Iterator[dict]:
    """Yield development scenarios; full has 2,304 per family."""
    if tier not in TIERS:
        raise ValueError(f"Unknown tier {tier!r}; choose from {tuple(TIERS)}")
    if not isinstance(seed, int):
        raise ValueError("Seed must be an integer")
    for family in FAMILIES:
        for i in range(TIERS[tier]):
            scenario = _retrieval(seed, i) if family == "retrieval" else _other(seed, family, i)
            validate_scenario(scenario)
            yield scenario
