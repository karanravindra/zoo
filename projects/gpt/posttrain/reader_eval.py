"""Reader-v1 behavioral evaluation and the exact, stop-aware reward used by RL."""

import hashlib
import json
import math
import os
import re
import string
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from data import IM_END, load_tokenizer
from loading import load_scoring_model
from posttrain.sft_data import chat_prompt, special_id

from zoo.artifacts import write_json
from zoo.utils.device import get_device


def normalize(text: str) -> str:
    """SQuAD-style case, punctuation, article and whitespace normalization."""
    text = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(answer: str, answers: list[str]) -> bool:
    """Permissive SQuAD-style comparison, not the RL reward."""
    return any(normalize(answer) == normalize(ref) for ref in answers)


def reward_normalize(text: str) -> str:
    """Ignore case, whitespace, standalone articles and one terminal period only."""
    if re.search(r"<\|[^>]*\|>", text) or any(
        unicodedata.category(c).startswith("C") and not c.isspace() for c in text
    ):
        return ""
    text = " ".join(text.casefold().split())
    if text.endswith("."):
        text = text[:-1].rstrip()
    return " ".join(word for word in text.split() if word not in ("a", "an", "the"))


def reward(answer: str, ended: bool, answers: list[str]) -> bool:
    normalized = reward_normalize(answer)
    return bool(ended and normalized and any(
        normalized == candidate for ref in answers if (candidate := reward_normalize(ref))
    ))


def token_f1(answer: str, answers: list[str]) -> float:
    """Maximum SQuAD-style token F1; unlike reward, punctuation is ignored."""
    def score(ref):
        a, b = normalize(answer).split(), normalize(ref).split()
        if not a or not b:
            return float(a == b)
        overlap = sum((Counter(a) & Counter(b)).values())
        return 2 * overlap / (len(a) + len(b))

    return max((score(ref) for ref in answers), default=0.0)


def checkpoints(locations, split):
    if not locations:
        raise ValueError("Pass at least one checkpoint")
    if split == "test" and (len(locations) != 1 or locations[0].is_dir()):
        raise ValueError("Test requires exactly one explicitly selected checkpoint file")
    paths = []
    for location in locations:
        location = Path(location)
        if location.is_dir():
            directory = location / "checkpoints"
            snapshots = sorted(directory.glob("reader-step=*.ckpt"),
                               key=lambda p: int(p.stem.split("=")[-1]))
            found = snapshots or [directory / "last.ckpt"]
        else:
            found = [location]
        for path in found:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.resolve() not in [p.resolve() for p in paths]:
                paths.append(path)
    return paths


def summarize(rows, key, group_size):
    """Summarize samples per case; incomplete groups never enter group rates."""
    populated = [r for r in rows if r.get(key)]
    if not populated:
        return {}
    samples = [s for r in populated for s in r[key]]
    result = {
        "cases": len(populated), "generations": len(samples),
        "em": sum(s["em"] for s in samples) / len(samples),
        "success": sum(s["passed"] for s in samples) / len(samples),
        "token_f1": sum(s["f1"] for s in samples) / len(samples),
        "end_rate": sum(s["ended"] for s in samples) / len(samples),
        "mean_tokens": sum(s["tokens"] for s in samples) / len(samples),
    }
    pairs = defaultdict(list)
    for row in populated:
        if row.get("pair_id"):
            pairs[row["pair_id"]].append(row)
    complete = [pair for pair in pairs.values() if len(pair) == 2]
    if complete:
        pair_metric = "paired_both_correct" if key == "greedy" else "paired_first_sample_both_correct"
        result[pair_metric] = sum(
            all(r[key][0]["passed"] for r in pair) for pair in complete
        ) / len(complete)
        result["complete_pairs"] = len(complete)
    if key == "samples":
        result["pass_at_1"] = sum(
            sum(s["passed"] for s in r[key]) / len(r[key]) for r in populated
        ) / len(populated)
        for k in (4, 32):
            if all(len(r[key]) >= k for r in populated):
                estimates = []
                for r in populated:
                    n = len(r[key])
                    c = sum(s["passed"] for s in r[key])
                    estimates.append(1 - math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 1.0)
                result[f"unbiased_pass_at_{k}"] = sum(estimates) / len(estimates)
        for label, selected in (("overall", populated), ("rl_eligible", [r for r in populated if r.get("rl_eligible", r["task"] == "passage")])):
            counts = [sum(s["passed"] for s in r[key][i:i + group_size])
                      for r in selected for i in range(0, len(r[key]) - group_size + 1, group_size)]
            if counts:
                mixed = sum(0 < n < group_size for n in counts)
                result[f"{label}_groups"] = len(counts)
                result[f"{label}_mixed_groups"] = mixed
                result[f"{label}_mixed_rate"] = mixed / len(counts)
                result[f"{label}_all_pass_rate"] = sum(n == group_size for n in counts) / len(counts)
                result[f"{label}_all_fail_rate"] = sum(n == 0 for n in counts) / len(counts)
                result[f"{label}_trial_gate"] = mixed / len(counts) >= 0.2
    return result


def metrics(rows, key, group_size):
    result = {"overall": summarize(rows, key, group_size)}
    for task in sorted({r["task"] for r in rows}):
        result[task] = summarize([r for r in rows if r["task"] == task], key, group_size)
    return result


@torch.inference_mode()
def generate(model, tok, case, count, max_new_tokens, temperature):
    prompt = chat_prompt(tok, case["messages"])
    if len(prompt) + max_new_tokens > model.cfg.block_size:
        raise ValueError(f"Case {case['id']}: prompt and response exceed context length")
    device = model.net.tok_emb.weight.device
    eos = special_id(tok, IM_END)
    x = torch.tensor([prompt] * count, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model.net.generate(x, max_new_tokens, temperature=temperature, top_k=None, eos_id=eos)
    results = []
    for row in output[:, len(prompt):].tolist():
        ended = eos in row
        tokens = row[:row.index(eos)] if ended else row
        answer = tok.decode(tokens).decode("utf-8", errors="replace")
        results.append(dict(answer=answer, ended=ended, tokens=len(tokens),
                            em=exact_match(answer, case["answers"]),
                            passed=reward(answer, ended, case["answers"]),
                            f1=token_f1(answer, case["answers"])))
    return results


def check_data_model(data, model_cfg, previous):
    """Reject incompatible prepared data or checkpoint tokenizer configurations."""
    if data.get("mix", "reader-v1") not in ("reader-v1", "reader-v2"):
        raise ValueError("The evaluation data must use mix reader-v1 or reader-v2")
    identity = (model_cfg.tokenizer, model_cfg.vocab_size)
    for field, value in zip(("tokenizer", "vocab_size"), identity):
        if field in data and data[field] != value:
            raise ValueError(f"Dataset {field} {data[field]!r} differs from checkpoint {value!r}")
    if previous is not None and identity != previous:
        raise ValueError("Checkpoints use different tokenizers or vocabulary sizes")
    return identity


def print_sampling(stats):
    parts = [f"pass@1={stats['pass_at_1']:.1%}"]
    for k in (4, 32):
        if f"unbiased_pass_at_{k}" in stats:
            parts.append(f"pass@{k}={stats[f'unbiased_pass_at_{k}']:.1%}")
    for label in ("overall", "rl_eligible"):
        if f"{label}_groups" in stats:
            parts.append(f"{label} mixed={stats[f'{label}_mixed_groups']}/{stats[f'{label}_groups']} "
                         f"({stats[f'{label}_mixed_rate']:.1%}), all-pass={stats[f'{label}_all_pass_rate']:.1%}, "
                         f"all-fail={stats[f'{label}_all_fail_rate']:.1%}")
    print("  sampled: " + "; ".join(parts))
    if "rl_eligible_trial_gate" in stats:
        print(f"  RL trial gate (mixed >=20%): {'GO' if stats['rl_eligible_trial_gate'] else 'NO-GO'}")
    else:
        print("  RL trial gate: NO-GO (no complete eligible groups)")


def write_selection(directory, path):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as f:
        temporary = f.name
        try:
            f.write(path + "\n")
            f.flush()
            os.replace(temporary, directory / "selected.txt")
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def run_reader_eval(cfg):
    if cfg.split not in ("dev", "test", "rl"):
        raise ValueError("Unknown split")
    if cfg.limit < 0 or cfg.samples < 0 or cfg.sample_top < 0 or cfg.group_size < 2 or cfg.max_new_tokens < 1:
        raise ValueError("Invalid limit, samples, sample_top, group_size or response budget")
    paths = checkpoints(cfg.ckpts, cfg.split)
    raw = Path(cfg.data).read_bytes()
    data = json.loads(raw)
    if data.get("mix", "reader-v1") not in ("reader-v1", "reader-v2"):
        raise ValueError("The evaluation data must use mix reader-v1 or reader-v2")
    cases = data[f"{cfg.split}_cases"]
    if cfg.limit:
        cases = cases[:cfg.limit]
    if not cases:
        raise ValueError(f"No {cfg.split} cases selected")
    for case in cases:
        if not case["answers"] or not case["messages"] or case["messages"][-1]["role"] != "user":
            raise ValueError(f"Invalid case {case.get('id')}: expected references and a final user turn")
    torch.manual_seed(cfg.seed)
    device = get_device()
    reports = []
    tokenizer_identity = None
    evaluation_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    for path in paths:
        model = load_scoring_model(path, device)
        tokenizer_identity = check_data_model(data, model.cfg, tokenizer_identity)
        tok = load_tokenizer(model.cfg)
        rows = [dict(case, greedy=generate(model, tok, case, 1, cfg.max_new_tokens, 0)) for case in cases]
        reports.append(dict(checkpoint=str(path.resolve()), checkpoint_size=path.stat().st_size,
                            checkpoint_mtime_ns=path.stat().st_mtime_ns, cases=rows,
                            greedy=metrics(rows, "greedy", cfg.group_size)))
        del model
    # Ranking only on dev. Other splits use the explicitly requested checkpoint(s) in input order.
    ranking = sorted(range(len(reports)), key=lambda i: -reports[i]["greedy"]["overall"]["success"]) if cfg.split == "dev" else list(range(len(reports)))
    selected = ranking[:cfg.sample_top] if cfg.samples else []
    for index in selected:
        path, report = paths[index], reports[index]
        model = load_scoring_model(path, device)
        check_data_model(data, model.cfg, tokenizer_identity)
        tok = load_tokenizer(model.cfg)
        torch.manual_seed(cfg.seed)
        for row in report["cases"]:
            row["samples"] = generate(model, tok, row, cfg.samples, cfg.max_new_tokens, 1.0)
        report["sampling"] = metrics(report["cases"], "samples", cfg.group_size)
        del model
    if cfg.split == "dev":
        # Only sampled candidates have a pass@32 estimate. Missing estimates keep
        # input order behind measured ties; no other split participates.
        ranking.sort(key=lambda i: (
            -reports[i]["greedy"]["overall"]["success"],
            -reports[i].get("sampling", {}).get("overall", {}).get("unbiased_pass_at_32", -1),
        ))
    recommendation = reports[ranking[0]]["checkpoint"] if cfg.split == "dev" else None
    metadata = dict(split=cfg.split, data=str(Path(cfg.data).resolve()), data_sha256=hashlib.sha256(raw).hexdigest(),
                    limit=cfg.limit, seed=cfg.seed, samples=cfg.samples, sample_top=cfg.sample_top,
                    group_size=cfg.group_size, max_new_tokens=cfg.max_new_tokens, temperature=1.0,
                    top_k=None, stop=IM_END, tokenizer=tokenizer_identity[0], vocab_size=tokenizer_identity[1],
                    rl_eligible="case rl_eligible if present, otherwise task == passage",
                    reward="stop-aware conservative normalization; EM and F1 use SQuAD-style normalization",
                    selection="dev greedy success, sampled unbiased pass@32 if available, then input order")
    for path, report in zip(paths, reports):
        run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        out = run_dir / "reader_eval" / evaluation_id / f"{path.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, dict(metadata=metadata, recommendation=recommendation, ranking=[reports[i]["checkpoint"] for i in ranking] if cfg.split == "dev" else None, **report))
        print(f"{path}: greedy success={report['greedy']['overall']['success']:.1%}; saved {out}")
        if report.get("sampling"):
            print_sampling(report["sampling"]["overall"])
        if cfg.wandb and (run_dir / "wandb").is_dir():
            from posttrain.chat_eval import log_chat_eval
            flat = {f"greedy/{k}": v for k, v in report["greedy"]["overall"].items() if isinstance(v, (int, float))}
            flat.update({f"sampling/{k}": v for k, v in report.get("sampling", {}).get("overall", {}).items() if isinstance(v, (int, float))})
            log_chat_eval(run_dir, flat, f"reader_eval/{cfg.split}/{path.stem}")
    if recommendation:
        print(f"Dev recommendation for RL: {recommendation}")
        if len(cfg.ckpts) == 1 and Path(cfg.ckpts[0]).is_dir():
            write_selection(Path(cfg.ckpts[0]) / "reader_eval", recommendation)
    elif cfg.split == "rl" and len(paths) == 1 and not reports[0].get("sampling"):
        print("RL trial gate: NO-GO (no sampled groups)")
