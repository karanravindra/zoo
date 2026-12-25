"""Deterministic reader SFT data; split documents before producing any variants."""

import hashlib
import random
import re
from collections import Counter, defaultdict

from posttrain.sft_data import REVISIONS, SQUAD, encode_conversation, token_counts, valid_conversation

# SHA256 of the 32 historical greedy-panel passages, not a dependency on its scratch file.
PANEL = set("""
0c8e1e29cedafa1cdc368da287fc5ceb26679c9b2c11123760b79fceb0283b3f
0db918cf93dd83cdbc4ddb72bc8b078a32ebf1c2dc955b572fbc01d61665d3a7
0fbd93fff718f8987c33a7da52f669936c72004b383bf2bb082bb5ae96744700
14726515a519c37e4446d133619e2a5896b98c848623ed10650db04407a29c75
181d9049457f9019a809b04fcc434c04837e13ea97eae479f761258fdd3bca1b
182634848d081b37c9d38b4a815fba2801917f80ceeda902bc4a8b1bb77ac1dd
21fc0e7b801b7221199b293c724cbf1ff299b324c6e811c7a03fb5229aa87a87
22457c95e4568f15987c2f7eaff5c6b4df05941a95de0f4bdbad20b959fee7c7
24fea2565633e4166a4a302ac559cbe556726d323a6ae3b67d380259c88732be
3abac66806bbf5996a15fee3b3d72cf5f52bd72dba5db6825658e2582745aedb
3ba76976d0dad7457d2d476110fab5ee215b49fe7e197389981bbb85886e2ec3
3cfec35f68f54f81f8310166c199a7f07ec54dcbe09b78ea28c9407184fd9741
3dc446f85851516ff5ef762c7b502523b92314f34b026be691966bbc2c058bda
414666613cf9fa96f83d162efeaf16ec2ea52a463282d0b2e193c5e36e8eca66
4cb08df8d00c330db23afb5af129580ac1c4437b39cc7557de63a8b111d7abe4
61f2553551ae6b83047f7355454a2ca017a428143365d1f0ad47f6dd01dbc6ed
69296e44a2a22a660a134690320c91b7a217adb6c2733ad776a1b4c0ef62b462
714fee269da5bf0ab19edacac6b230457f2e61909cc2f67ed6942e365a3cba1f
7233af2cf0fe8eef08f080e4f153cb8c3e43f1b7288dc737489d9cf7be67a29f
7df6faae258d409de0ae8a4e193fc099c32995566d475ab601795567925e75eb
9179c8f4ee462e278950fa59268cc09cbef16e28b0654fea0b0736db2b967796
94bda56c040c1f3e745cae6099488ab1fae8584105d9dbb5be29fd0e3ea55b07
99a201a40032ce3d1338c15f4af0940682ca20f3ad2a9ba8ad7276c23b026a51
9c8c66172d699e5029292e24f94d338da10e7068165932037d2499812a3c179b
aa681b6c7d1a2367ebf36bb39734e4d4b923b5605ff91c3720031204a2a479a6
b2b1909afd021ace1aa4c255b7b6c6bb48620e6253001ddce55fd352c458b0d1
c56d9ce9f4030093a35de9eecff1f42f4b6a2a04ccb7d561b196b5d1b584c554
d1f67cf3860b30a2088925ccbeb8c14a8c5994a2addb85d021a89c76abe9bb2f
df806129cf002e3f306e32275004d0d728143f08e02d53f30b38281f52e4aa79
e6df4440ff2b8d131a28947a6e46e63948ebc1b4b9c7c987a90b69f59c0c3e1d
e83796106923fb4c041f48e03aac86a7ce1c0ca388e14d335f5261ec964785b9
fd5a552211149231e544e6442834ce1d4e83af381af05c00db894e1c2c8cc09b
""".split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def msg(role, content):
    return {"role": role, "content": content}


def prompt(context, question, style):
    templates = (
        "Answer using a short span from the passage.\n\n{}\n\nQuestion: {}",
        "Please read this and answer briefly; if it does not say, answer Not stated.\n\n{}\n\n{}",
        "{}\n\n{}",
    )
    return templates[style].format(context, question)


def squad_case(row, task, style):
    context = row["context"]
    answers = list(dict.fromkeys(a.strip() for a in row["answers"]["text"] if a.strip()))
    if not answers or not row["question"].strip():
        return None
    starts = row["answers"]["answer_start"]
    if len(starts) != len(row["answers"]["text"]) or any(
        context[start:start + len(answer)] != answer
        for start, answer in zip(starts, row["answers"]["text"])
    ):
        return None
    if task == "short":
        # Include adjacent sentences, never cut the annotated answer. Reject uncertain boundaries.
        start, end = starts[0], starts[0] + len(row["answers"]["text"][0])
        bounds = [0] + [m.end() for m in re.finditer(r'[.!?]\s+', context)] + [len(context)]
        i = next((i for i in range(len(bounds) - 1) if bounds[i] <= start < bounds[i + 1]), None)
        if i is None or end > bounds[i + 1]:
            return None
        context = context[bounds[max(0, i - 1)]:bounds[min(len(bounds) - 1, i + 2)]].strip()
        if len(context) >= len(row["context"]):
            return None
        answers = [a for a in answers if a in context]
        if not answers:
            return None
    return {"id": f"{task}:{row['id']}", "task": task,
            "messages": [msg("user", prompt(context, row["question"], style))], "answers": answers}


NAMES = {
    "train": ("Ari", "Bea", "Cleo", "Dara", "Eli", "Faye", "Gabe", "Hana", "Ivo", "Jade", "Kira", "Luca", "Mina", "Nora", "Omar", "Pia", "Quinn", "Ravi", "Sora", "Tess"),
    "dev": ("Uma", "Vera", "Willa", "Xena", "Yara", "Zane", "Alba", "Boris", "Celia", "Dion"),
    "test": ("Erin", "Felix", "Greta", "Hugo", "Ida", "Jonas", "Kato", "Leila", "Marek", "Nadia"),
}
FIELDS = {
    "destination": ("Oslo", "Lima", "Kyoto", "Accra", "Perth", "Riga", "Delhi", "Quito"),
    "parcel weight": ("2 kg", "3 kg", "5 kg", "7 kg", "9 kg", "12 kg", "15 kg", "20 kg"),
    "appointment date": ("May 3", "June 8", "July 12", "March 5", "April 9", "August 4", "October 6", "January 7"),
    "assistant": ("Milo", "Rosa", "Zoe", "Theo", "Anya", "Otis", "Remy", "Viktor"),
    "folder color": ("amber", "blue", "coral", "green", "indigo", "ivory", "lilac", "orange"),
}


def synthetic(task, split, i, seed, style, member=0):
    rng = random.Random(f"{seed}:{split}:{task}:{i}")
    a, b = rng.sample(NAMES[split], 2)
    fields = list(FIELDS)
    field = fields[i % len(fields)]
    other_fields = rng.sample([f for f in fields if f != field], 2)
    x, y, changed = rng.sample(FIELDS[field], 3)
    extras = {f: rng.sample(FIELDS[f], 2) for f in other_fields}
    if member:
        x, y = y, x
    order = rng.randrange(2)
    target = rng.randrange(2)
    entries = [(a, x, 0), (b, y, 1)]
    if order:
        entries.reverse()
    statements = {
        "train": "{}'s {} is {}.",
        "dev": "For {}, the {} is {}.",
        "test": "The {} for {} is {}.",
    }
    questions = {
        "train": "What is {}'s {}?",
        "dev": "Which {} is recorded for {}?",
        "test": "Give the {} associated with {}.",
    }
    def statement(name, field, value):
        if split == "test":
            return statements[split].format(field, name, value)
        return statements[split].format(name, field, value)

    def question(name, field):
        if split == "train":
            return questions[split].format(name, field)
        return questions[split].format(field, name)

    facts = []
    for name, value, index in entries:
        # The absent case has the same two facts per entity, but neither is the queried field.
        fact_fields = other_fields if task == "absent" else [field, other_fields[0]]
        for f in fact_fields:
            facts.append(statement(name, f, value if f == field else extras[f][index]))
    context = " ".join(facts)
    name, answer = [(a, x), (b, y)][target]
    pair_id = f"{split}:swap:{i}"
    if task == "swap":
        return {"id": f"{pair_id}:{member}", "task": task,
                "messages": [msg("user", prompt(context, question(name, field), style))],
                "answers": [answer], "pair_id": pair_id}
    if task == "absent":
        return {"id": f"{split}:absent:{i}", "task": task,
                "messages": [msg("user", prompt(context, question(name, field), style))],
                "answers": ["Not stated"]}
    other_name, other_answer = [(b, y), (a, x)][target]
    mode = i % 3
    first_name, first_answer = name, answer
    if mode == 0:
        follow = {
            "train": f"Correction: {name}'s {field} is now {changed}. What is it now?",
            "dev": f"Update: for {name}, the {field} has changed to {changed}. Which value applies now?",
            "test": f"New information: the {field} for {name} is {changed} instead. Give the current value.",
        }[split]
        answer = changed
    elif mode == 1:
        follow = {
            "train": f"And what is {other_name}'s {field}?",
            "dev": f"How about the {field} for {other_name}?",
            "test": f"Now give the {field} associated with {other_name}.",
        }[split]
        answer = other_answer
    else:
        follow = {"train": "Please repeat that answer.", "dev": "Could you say that value again?",
                  "test": "Repeat the value you just gave."}[split]
    return {"id": f"{split}:followup:{i}", "task": task,
            "messages": [msg("user", prompt(context, question(first_name, field), style)),
                         msg("assistant", first_answer), msg("user", follow)], "answers": [answer]}


def encoded(case, tok, limit):
    messages = case["messages"] + [msg("assistant", case["answers"][0])]
    if not valid_conversation(messages):
        return None
    ids, labels = encode_conversation(tok, messages)
    return (ids, labels) if len(ids) <= limit else None


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["title"]].append(row)
    return result


def prepare_reader(cfg, tok, splits=None, *, rl_count=8000, heldout_count=512):
    if splits is None:
        from datasets import load_dataset
        splits = load_dataset(SQUAD, revision=REVISIONS[SQUAD])
    train_groups, val_groups = groups(splits["train"]), groups(splits["validation"])
    panel_titles = {r["title"] for rows in val_groups.values() for r in rows if digest(r["context"]) in PANEL}
    # The same title or context is never allowed to cross any boundary.
    forbidden = set(val_groups) | panel_titles
    train_groups = {k: v for k, v in train_groups.items() if k not in forbidden}
    val_groups = {k: v for k, v in val_groups.items() if k not in panel_titles}
    rng = random.Random(cfg.seed)
    titles = sorted(train_groups)
    rng.shuffle(titles)
    rl_rows, rl_titles, train_titles = [], set(), set()
    for title in titles:
        if len(rl_rows) < rl_count:
            rl_titles.add(title)
            rl_rows.extend(train_groups[title])
        else:
            train_titles.add(title)
    # Reserve extra complete documents until enough examples survive strict filtering.
    def rl_candidates(rows):
        for row in rows:
            case = squad_case(row, "passage", 0)
            if case and all(len(tok.encode(a)) <= 31 and re.sub(r"\b(a|an|the)\b|[^\w\s]", "", a.casefold()).strip()
                            and row["context"].casefold().count(a.casefold()) == 1 for a in case["answers"]):
                if encoded(case, tok, cfg.max_length):
                    yield case
    rl_cases = list(rl_candidates(rl_rows))
    while len(rl_cases) < rl_count and train_titles:
        title = next(t for t in titles if t in train_titles)
        train_titles.remove(title)
        rl_titles.add(title)
        rl_cases.extend(rl_candidates(train_groups[title]))
    if len(rl_cases) < rl_count:
        raise ValueError(f"Only {len(rl_cases)} eligible RL cases; need {rl_count}")
    rng.shuffle(rl_cases)
    rl_cases = rl_cases[:rl_count]
    vtitles = sorted(val_groups)
    rng.shuffle(vtitles)
    dev_titles, test_titles = set(vtitles[::2]), set(vtitles[1::2])
    pools = {
        "train": [r for t in titles if t in train_titles for r in train_groups[t]],
        "dev": [r for t in vtitles if t in dev_titles for r in val_groups[t]],
        "test": [r for t in vtitles if t in test_titles for r in val_groups[t]],
    }
    # Contexts sometimes occur under different titles; fail rather than silently leak.
    context_sets = [set(digest(r["context"]) for r in rows) for rows in (
        pools["train"], rl_rows + [r for t in rl_titles for r in train_groups[t]],
        pools["dev"], pools["test"])]
    if any(a & b for i, a in enumerate(context_sets) for b in context_sets[i + 1:]):
        raise ValueError("SQuAD context appears across document partitions")
    for rows in pools.values():
        rng.shuffle(rows)

    def build(split, counts):
        cases, batches, stats = [], [], {}
        used_squad_ids = set()
        for task, count in counts.items():
            selected, batch = [], []
            if not count:
                stats[task] = token_counts(batch)
                continue
            if task in ("passage", "short"):
                candidates = (squad_case(row, task, (i % 4 > 1) + (i % 4 == 3))
                              for i, row in enumerate(pools[split]))
            elif task == "swap":
                candidates = (synthetic(task, split, i // 2, cfg.seed, ((i // 2) % 4 > 1) + ((i // 2) % 4 == 3), i % 2)
                              for i in range(count))
            else:
                candidates = (synthetic(task, split, i, cfg.seed, (i % 4 > 1) + (i % 4 == 3)) for i in range(count))
            for case in candidates:
                if case is None:
                    continue
                source_id = case["id"].split(":", 1)[1] if task in ("passage", "short") else None
                if source_id in used_squad_ids:
                    continue
                item = encoded(case, tok, cfg.max_length)
                if item is not None and all(len(tok.encode(a)) <= 31 for a in case["answers"]):
                    selected.append(case)
                    batch.append(item)
                    if source_id is not None:
                        used_squad_ids.add(source_id)
                if len(batch) == count:
                    break
            if len(batch) != count:
                raise ValueError(f"{split}/{task}: found {len(batch)} of {count}")
            cases.extend(selected)
            batches.extend(batch)
            stats[task] = token_counts(batch)
        order = list(range(len(cases)))
        rng.shuffle(order)
        return [cases[i] for i in order], [batches[i] for i in order], stats

    n = cfg.train_examples or 64000
    weights = (40000, 8000, 8000, 4000, 4000)
    cumulative = 0
    counts = {}
    for task, weight in zip(("passage", "short", "swap", "followup", "absent"), weights):
        prev = cumulative
        cumulative += weight
        counts[task] = round(n * cumulative / 64000) - round(n * prev / 64000)
    # A swap pair is indivisible.
    if counts["swap"] % 2:
        counts["swap"] -= 1
        counts["passage"] += 1
    def held_counts(n):
        swap = 2 * (n // 10)
        remaining = n - swap
        q, r = divmod(remaining, 4)
        return dict(zip(("passage", "short", "swap", "followup", "absent"),
                        (q + (r > 0), q + (r > 1), swap, q + (r > 2), q)))
    _, train, train_stats = build("train", counts)
    dev, _, _ = build("dev", held_counts(heldout_count))
    test, _, _ = build("test", held_counts(heldout_count))
    # Validation loss uses a separately sized prefix of dev; no test cases enter it.
    if cfg.val_examples > len(dev):
        raise ValueError("val_examples exceeds reader dev case count")
    val = [encoded(c, tok, cfg.max_length) for c in dev[:cfg.val_examples]]
    provenance = {"dataset": SQUAD, "revision": REVISIONS[SQUAD], "panel_passage_hashes": len(PANEL),
                  "excluded_panel_titles": len(panel_titles),
                  "titles": {"train": len(train_titles), "rl": len(rl_titles), "dev": len(dev_titles), "test": len(test_titles)},
                  "cases": {"train": counts, "dev": dict(Counter(c["task"] for c in dev)),
                            "test": dict(Counter(c["task"] for c in test)), "rl": len(rl_cases)}}
    print(f"reader-v1 provenance: {provenance}", flush=True)
    return {"revisions": {SQUAD: REVISIONS[SQUAD]}, "train": train, "val": val,
            "train_sources": train_stats, "val_sources": {"dev": token_counts(val)},
            "dev_cases": dev, "test_cases": test, "rl_cases": rl_cases, "provenance": provenance}
