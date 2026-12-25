"""Prepare complete, deduplicated SFT conversations and assistant-only labels."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from config import Config, PrepareSFTConfig
from data import EOT, IM_END, IM_START, SPECIALS, load_tokenizer

from zoo.artifacts import write_json
from zoo.paths import DATA_ROOT

DATASET = "HuggingFaceTB/smol-smoltalk"
REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SFT_DATA = DATA_ROOT / "gpt" / "sft" / "smol-smoltalk.json"
IGNORE = -100
SMOLTALK = "HuggingFaceTB/smoltalk"
SQUAD = "rajpurkar/squad"
DOLLY = "databricks/databricks-dolly-15k"
EVERYDAY = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
REVISIONS = {
    SMOLTALK: "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
    SQUAD: "7b6d24c440a36b6815f21b70d25016731768db1f",
    DOLLY: "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
    EVERYDAY: "14f543216b9ba42b6b951dc5bd199460d193b162",
}
# Dataset, subset, number of train/validation examples, longest assistant reply.
SHORT_MIX = (
    (SMOLTALK, "smol-magpie-ultra", 10_000, 75, 256),
    (SMOLTALK, "smol-constraints", 10_000, 100, 128),
    (SMOLTALK, "smol-rewrite", 10_000, 100, 128),
    (SQUAD, None, 10_000, 110, 32),
    (DOLLY, None, 3_000, 65, 128),
    (EVERYDAY, None, 1_500, 50, 128),
)
GROUNDED_MIX = (
    (SMOLTALK, "smol-magpie-ultra", 5_000, 35, 256),
    (SMOLTALK, "smol-constraints", 10_000, 50, 128),
    (SMOLTALK, "smol-rewrite", 25_000, 100, 192),
    (SMOLTALK, "smol-summarize", 20_000, 65, 128),
    (SQUAD, None, 35_000, 120, 32),
    (SQUAD, "json", 4_000, 40, 64),
    (SQUAD, "followup", 4_000, 40, 64),
    (DOLLY, None, 3_000, 30, 128),
    (EVERYDAY, None, 1_500, 20, 128),
)


def special_id(tok, marker: str) -> int:
    (token,) = tok.encode(marker).tolist()
    return token


def chat_header(tok, role: str) -> list[int]:
    return tok.encode(f"{IM_START}{role}\n").tolist()


def chat_turn(tok, message: dict) -> tuple[list[int], list[int]]:
    return chat_header(tok, message["role"]), tok.encode(message["content"] + IM_END).tolist()


def chat_prompt(tok, messages: list[dict]) -> list[int]:
    ids = [special_id(tok, EOT)]
    newline = tok.encode("\n").tolist()
    for message in messages:
        header, body = chat_turn(tok, message)
        ids.extend(header + body + newline)
    return ids + chat_header(tok, "assistant")


def encode_conversation(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Encode the same turn boundaries as generation; supervise reply content and its end marker."""
    ids = [special_id(tok, EOT)]
    labels = [IGNORE]
    newline = tok.encode("\n").tolist()
    for message in messages:
        header, body = chat_turn(tok, message)
        ids.extend(header + body + newline)
        labels.extend([IGNORE] * len(header))
        labels.extend(body if message["role"] == "assistant" else [IGNORE] * len(body))
        labels.extend([IGNORE] * len(newline))
    return ids, labels


def valid_conversation(messages: list[dict]) -> bool:
    roles = [m["role"] for m in messages]
    if roles[:1] == ["system"]:
        roles = roles[1:]
    if not roles or roles != ["user", "assistant"] * (len(roles) // 2):
        return False
    return all(isinstance(m["content"], str) and m["content"].strip()
               and not any(marker in m["content"] for marker in SPECIALS) for m in messages)


def collect(rows, tok, max_length: int, count: int, seen: set[str], *, max_reply: int = 0, all_user_turns: bool = False) -> tuple[list, Counter]:
    examples, sources = [], Counter()
    if not count:
        return examples, sources
    for row in rows:
        messages = row["messages"]
        if not valid_conversation(messages):
            continue
        user_turns = [" ".join(m["content"].casefold().split()) for m in messages if m["role"] == "user"]
        key = "\n".join(user_turns) if all_user_turns else user_turns[0]
        if key in seen:
            continue
        if max_reply and any(len(tok.encode(m["content"])) > max_reply for m in messages if m["role"] == "assistant"):
            continue
        ids, labels = encode_conversation(tok, messages)
        if len(ids) > max_length:
            continue
        seen.add(key)
        examples.append((ids, labels))
        sources[row["source"]] += 1
        if len(examples) == count:
            return examples, sources
    raise ValueError(f"Found only {len(examples):,} of {count:,} usable conversations")


def public_rows(rows, dataset: str, source: str):
    for row in rows:
        if dataset == SQUAD:
            prompt = f"Answer using a short span from the passage.\n\n{row['context']}\n\nQuestion: {row['question']}"
            answer = row["answers"]["text"][0]
            if source == "squad-json":
                prompt = f'{row["context"]}\n\nQuestion: {row["question"]}\nReturn just a JSON object with one string key, "answer".'
                answer = json.dumps({"answer": answer}, ensure_ascii=False)
            elif source == "squad-followup":
                yield {"source": source, "messages": [
                    {"role": "user", "content": prompt}, {"role": "assistant", "content": answer},
                    {"role": "user", "content": 'Now give the same answer in a JSON object with the key "answer".'},
                    {"role": "assistant", "content": json.dumps({"answer": answer}, ensure_ascii=False)},
                ]}
                continue
        elif dataset == DOLLY:
            if row["category"] not in {"closed_qa", "information_extraction", "classification"}:
                continue
            prompt = "\n\n".join(part for part in (row["context"], row["instruction"]) if part)
            answer = row["response"]
        else:
            yield {"messages": row["messages"], "source": source}
            continue
        yield {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}], "source": source}


def token_counts(examples: list) -> dict:
    return {
        "examples": len(examples),
        "tokens": sum(len(ids) for ids, _ in examples),
        "assistant_tokens": sum(label != IGNORE for _, labels in examples for label in labels),
    }


def prepare_public_mix(cfg: PrepareSFTConfig, tok, recipe: tuple) -> dict:
    import random

    from datasets import load_dataset

    total = sum(row[2] for row in recipe)
    train_count = cfg.train_examples or total
    loads = []
    squad_splits = {}
    for dataset, subset, train_quota, val_quota, max_reply in recipe:
        if dataset == SQUAD:
            if not squad_splits:
                squad_splits = load_dataset(dataset, revision=REVISIONS[dataset])
            splits = squad_splits
        else:
            splits = load_dataset(dataset, subset, revision=REVISIONS[dataset])
        if dataset == DOLLY:
            parts = splits["train"].train_test_split(test_size=1000, seed=cfg.seed)
            train, val = parts["train"], parts["test"]
        elif dataset == EVERYDAY:
            train, val = splits["train_sft"], splits["test_sft"]
        else:
            train, val = splits["train"], splits["validation" if dataset == SQUAD else "test"]
        source = subset or dataset.rsplit("/", 1)[-1]
        if dataset == SQUAD and recipe == GROUNDED_MIX:
            # Keep the examples used for direct answers and the two JSON tasks disjoint.
            shards = {None: range(8), "json": (8,), "followup": (9,)}[subset]
            train, val = (split.select([i for i in range(len(split)) if i % 10 in shards]) for split in (train, val))
            source = f"squad-{subset}" if subset else "squad"
        loads.append((dataset, source, {"train": train, "val": val}, {"train": train_quota, "val": val_quota}, max_reply))

    data: dict = {"revisions": REVISIONS}
    seen: set[str] = set()
    for name, count in (("val", cfg.val_examples), ("train", train_count)):
        examples, stats = [], {}
        quota_total = sum(quotas[name] for _, _, _, quotas, _ in loads)
        cumulative = 0
        for dataset, source, splits, quotas, max_reply in loads:
            cumulative += quotas[name]
            quota = round(count * cumulative / quota_total) - len(examples)
            rows = public_rows(splits[name].shuffle(seed=cfg.seed), dataset, source)
            print(f"Selecting {quota:,} {name} examples from {source}", flush=True)
            batch, _ = collect(rows, tok, cfg.max_length, quota, seen, max_reply=max_reply, all_user_turns=True)
            stats[source] = token_counts(batch)
            examples.extend(batch)
        random.Random(cfg.seed).shuffle(examples)
        data[name] = examples
        data[f"{name}_sources"] = stats
    return data


def prepare_sft(cfg: PrepareSFTConfig) -> None:
    from datasets import load_dataset

    if cfg.train_examples < 0 or min(cfg.val_examples, cfg.max_length) < 1:
        raise ValueError("Validation count and max length must be positive; training count can be 0 for the preset default")
    out = Path(cfg.out) if cfg.out else SFT_DATA.with_name(f"{cfg.mix}.json")
    if cfg.mix == "reader-v2" and out.resolve() == SFT_DATA.with_name("reader-v1.json").resolve():
        raise ValueError("reader-v2 cannot overwrite reader-v1")
    tok = load_tokenizer(Config(tokenizer=cfg.tokenizer, vocab_size=cfg.vocab_size))
    settings = asdict(cfg)
    settings.pop("out")
    if cfg.mix == "reader-v2":
        from posttrain.reader_v2 import prepare_reader_v2

        data = settings | prepare_reader_v2(cfg, tok, SFT_DATA.with_name("reader-v1.json"))
    elif cfg.mix == "reader-v1":
        from posttrain.reader_data import prepare_reader

        data = settings | prepare_reader(cfg, tok)
    elif cfg.mix != "smol-smoltalk":
        recipe = GROUNDED_MIX if cfg.mix == "grounded-instructions" else SHORT_MIX
        data = settings | prepare_public_mix(cfg, tok, recipe)
    else:
        data = {"dataset": DATASET, "revision": REVISION, **settings}
        seen: set[str] = set()
        for split, name, count in (("test", "val", cfg.val_examples), ("train", "train", cfg.train_examples or 20_000)):
            rows = load_dataset(DATASET, split=split, revision=REVISION).shuffle(seed=cfg.seed)
            data[name], sources = collect(rows, tok, cfg.max_length, count, seen)
            data[f"{name}_sources"] = dict(sources)
    for name in ("train", "val"):
        data[f"{name}_stats"] = token_counts(data[name])
        print(f"{name}: {data[f'{name}_stats']}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, data, indent=None)
    print(f"Saved {out}")
