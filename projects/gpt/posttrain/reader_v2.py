"""Extend the existing reader-v1 artifact without regenerating its held-out panels."""

import hashlib
import json
import random
import re
from collections import Counter

from data import IM_END
from posttrain.sft_data import (DATASET, REVISION, REVISIONS, SMOLTALK, chat_header,
                      encode_conversation, special_id, token_counts, valid_conversation)


def norm(text):
    return " ".join(text.casefold().split())


def user_keys(ids, tok):
    header = chat_header(tok, "user")
    end = special_id(tok, IM_END)
    result = []
    i = 0
    while i <= len(ids) - len(header):
        if ids[i:i + len(header)] == header:
            start = i + len(header)
            stop = ids.index(end, start)
            result.append(norm(tok.decode(ids[start:stop]).decode("utf-8", errors="replace")))
            i = stop + 1
        else:
            i += 1
    return result


def synthetic_v2(task, i):
    # The first 8k correction questions and all absent questions are matched.
    rng = random.Random(f"reader-v2:pair:{i}")
    item = f"item {i:05d}"
    field, values = rng.choice([
        ("pickup day", ("Monday", "Tuesday", "Friday", "Sunday")),
        ("storage shelf", ("north", "south", "east", "west")),
        ("ticket class", ("basic", "standard", "flexible", "premium")),
        ("meeting room", ("Alder", "Birch", "Cedar", "Maple")),
        ("delivery method", ("courier", "mail", "pickup", "freight")),
    ])
    old, new = rng.sample(values, 2)
    team = rng.choice(("Orchid", "Willow", "Juniper", "Acorn"))
    question = rng.choice([
        f"What is the {field} for {item}? If the record does not provide it, say Not stated.",
        f"Give the {field} for {item}, or Not stated if it is missing.",
        f"Identify the {field} for {item} from this entry. If unavailable, reply Not stated.",
        f"Does the entry specify the {field} for {item}? Give the value or Not stated.",
    ])
    fact = f"{field} is {old}" if task == "correction" else "note is archived"
    context = f"Record {item}: team is {team}; status is ready; {fact}."
    first = f"{context}\n\n{question}"
    if task == "correction":
        follow = rng.choice([
            f"The record for {item} was wrong; the {field} should be {new}. Give the corrected value.",
            f"For {item}, replace {old} with {new} for the {field}. What is the current value?",
            f"Correction for {item}: {field} is {new}, not {old}. Answer again.",
            f"Actually, use {new} as the {field} for {item}. What should it say?",
        ])
        return [{"role": "user", "content": first}, {"role": "assistant", "content": old},
                {"role": "user", "content": follow}, {"role": "assistant", "content": new}]
    return [{"role": "user", "content": first},
            {"role": "assistant", "content": "Not stated"}]


def editing_ok(messages):
    # Conservative surface filter, not a factuality guarantee; never edit source replies.
    text = " ".join(m["content"] for m in messages if m["role"] == "assistant")
    users = " ".join(m["content"] for m in messages if m["role"] == "user")
    if set(re.findall(r"\b\d+(?:[.,]\d+)*\b", text)) - set(re.findall(r"\b\d+(?:[.,]\d+)*\b", users)):
        return False
    return not re.search(
        r"(?i)\b(?:i (?:have |(?:'ve )?)?made (?:a few |the following |some )?changes|"
        r"(?:here (?:are|is)|summary of) (?:the |some )?(?:changes|edits)|"
        r"changes (?:made|include)|explanation of (?:the )?(?:changes|edits))\b", text)


SUMMARY_STOP = set("""
about after again also been before being between both could does each from have having into
just more most much must only other over same should some such than that their them then there
these they this those through under very what when where which while with would your
according based brief concise describe describes following given important including information
input main mentioned news objective provide provided report reported says said source summary
summarize text using article content details points sentence sentences
""".split())
PRONOUNS = {
    "first": set("i me my mine myself we us our ours ourselves".split()),
    "second": set("you your yours yourself yourselves".split()),
    "third": set("he him his himself she her hers herself it its itself they them their theirs themselves".split()),
}


def summary_ok(messages):
    instruction = " ".join(m["content"] for m in messages if m["role"] in ("system", "user"))
    reply = " ".join(m["content"] for m in messages if m["role"] == "assistant")
    words = set(re.findall(r"[a-z]+", reply.casefold()))
    for clause in re.findall(r"(?i)\b(?:without|avoid|avoiding|exclude|excluding|do not use|don't use|no)\b[^.!?\n]{0,100}\bpronouns?\b", instruction):
        for person in PRONOUNS:
            if re.search(rf"\b{person}[- ]person\b", clause.casefold()) or re.search(
                    rf"\b{person}\b", clause.casefold()):
                if words & PRONOUNS[person]:
                    return False
    def content(text):
        return [w[:6] for w in re.findall(r"[a-z]+", text.casefold())
                if len(w) >= 4 and w not in SUMMARY_STOP]
    source = set(content(" ".join(m["content"] for m in messages if m["role"] == "user")))
    reply_words = content(reply)
    unsupported = [word not in source for word in reply_words]
    if sum(unsupported) >= 4 and sum(unsupported) / max(1, len(unsupported)) > 0.5:
        return False
    return not any(all(unsupported[i:i + 3]) for i in range(len(unsupported) - 2))


def prepare_reader_v2(cfg, tok, seed_path, *, quotas=None, load=None):
    if (cfg.tokenizer, cfg.vocab_size, cfg.max_length, cfg.seed, cfg.val_examples, cfg.train_examples) != (
            "base", 16384, 512, 0, 512, 0):
        raise ValueError("reader-v2 requires base/16384, max-length 512, seed 0, val-examples 512, train-examples 0")
    raw = seed_path.read_bytes()
    base = json.loads(raw)
    if (base.get("mix"), base.get("tokenizer"), base.get("vocab_size"), base.get("max_length"),
            base.get("seed"), len(base.get("train", [])), len(base.get("val", []))) != (
            "reader-v1", "base", 16384, 512, 0, 64000, 512):
        raise ValueError("reader-v2 requires the full compatible reader-v1 seed artifact")
    if not all(base.get(k) for k in ("dev_cases", "test_cases", "rl_cases", "provenance")):
        raise ValueError("reader-v1 seed lacks held-out panels or provenance")
    quotas = quotas or {"correction": 16000, "absent": 8000, "smol-rewrite": 16000,
                        "smol-summarize": 16000, "short-instructions": 8000}
    seen = set()
    for ids, _ in base["train"] + base["val"]:
        seen.update(user_keys(ids, tok))
    protected = set()
    for name in ("dev_cases", "test_cases", "rl_cases"):
        for case in base[name]:
            for message in case["messages"]:
                if message["role"] == "user":
                    text = norm(message["content"])
                    seen.add(text)
                    protected.update(norm(part) for part in message["content"].split("\n\n") if len(part) >= 100)
    # Index long held-out passages by a fixed prefix to avoid scanning thousands of strings per row.
    prefixes = {p[:80] for p in protected}
    rejected = Counter()
    stats = {}
    additions = []

    def select(rows, source, quota, max_reply):
        batch = []
        for messages in rows:
            if not valid_conversation(messages):
                rejected[f"{source}/invalid"] += 1
                continue
            keys = [norm(m["content"]) for m in messages if m["role"] == "user"]
            if any(k in seen for k in keys) or any(
                    k[i:i + 80] in prefixes for k in keys for i in range(max(0, len(k) - 79))):
                rejected[f"{source}/overlap"] += 1
                continue
            if source == "smol-rewrite" and not editing_ok(messages):
                rejected[f"{source}/commentary"] += 1
                continue
            if source == "smol-summarize" and not summary_ok(messages):
                rejected[f"{source}/fidelity_heuristic"] += 1
                continue
            if any(len(tok.encode(m["content"])) > max_reply for m in messages if m["role"] == "assistant"):
                rejected[f"{source}/long_reply"] += 1
                continue
            item = encode_conversation(tok, messages)
            if len(item[0]) > 512:
                rejected[f"{source}/long_conversation"] += 1
                continue
            seen.update(keys)
            batch.append(item)
            if len(batch) == quota:
                break
        if len(batch) != quota:
            raise ValueError(f"{source}: found {len(batch)} of {quota} usable conversations")
        stats[source] = token_counts(batch)
        additions.extend(batch)
        print(f"reader-v2 {source}: {stats[source]}", flush=True)

    for source in ("correction", "absent"):
        select((synthetic_v2(source, i) for i in range(quotas[source] * 5)), source, quotas[source], 128)
    if load is None:
        from datasets import load_dataset
        load = load_dataset
    for source in ("smol-rewrite", "smol-summarize"):
        rows = load(SMOLTALK, source, split="train", revision=REVISIONS[SMOLTALK]).shuffle(seed=0)
        select((row["messages"] for row in rows), source, quotas[source], 128)
    rows = load(DATASET, split="train", revision=REVISION).shuffle(seed=0)
    select((row["messages"] for row in rows if row["source"] in
            {"smol-constraints", "smol-contraints", "smol-magpie-ultra-short"}),
           "short-instructions", quotas["short-instructions"], 128)
    random.Random(0).shuffle(additions)
    data = {k: base[k] for k in ("val", "val_sources", "dev_cases", "test_cases", "rl_cases")}
    data["train"] = base["train"] + additions
    data["train_sources"] = {"reader-v1": base["train_stats"], **stats}
    data["revisions"] = {**base["revisions"], SMOLTALK: REVISIONS[SMOLTALK], DATASET: REVISION}
    data["provenance"] = {"reader_v1_sha256": hashlib.sha256(raw).hexdigest(),
                          "reader_v1": base["provenance"], "additions": stats,
                          "rejected": dict(rejected), "revisions": data["revisions"],
                          "dedup": "normalized individual user turns and held-out passage prefixes"}
    return data
