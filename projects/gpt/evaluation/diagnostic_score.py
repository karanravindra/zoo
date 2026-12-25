"""Score diagnostic scenarios without discarding any of their evidence."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from posttrain.chat import generate_reply
from data import SPECIALS, load_tokenizer
from evaluation.evals import Scorer
from loading import load_scoring_model
from posttrain.sft_data import chat_prompt
from zoo.utils.device import get_device, is_available


def _normal(text: str) -> str:
    return " ".join(text.casefold().split())


def _user(case: dict) -> str:
    return f"{case['context']}\n\n{case['question']}" if case["context"] else case["question"]


def _base(scenario: dict, scorer: Scorer, batch_size: int) -> None:
    jobs = []
    for case in scenario["cases"]:
        candidates = case["candidates"]
        if len(candidates) < 2 or len(set(candidates)) != len(candidates) or case["answer"] not in candidates:
            raise ValueError(f"{scenario['id']}/{case['id']}: need distinct candidates including the answer and a wrong answer")
        ctx = scorer.encode(case["prompt"])
        for candidate in candidates:
            cont = scorer.encode(" " + candidate)
            if not cont:
                raise ValueError(f"{scenario['id']}/{case['id']}: empty candidate encoding")
            if len(ctx or [scorer.eot]) + len(cont) - 1 > scorer.bs:
                raise ValueError(f"{scenario['id']}/{case['id']}: candidate exceeds model context")
            jobs.append((case, candidate, ctx, cont))
    values = {}
    for start in range(0, len(jobs), batch_size):
        group = jobs[start:start + batch_size]
        scores, _ = scorer.score([j[2] for j in group], [j[3] for j in group], "diagnostic")
        for (case, candidate, _, _), value in zip(group, scores, strict=True):
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{scenario['id']}/{case['id']}: non-finite log probability")
            values.setdefault(case["id"], {})[candidate] = value
    for case in scenario["cases"]:
        scores = values[case["id"]]
        best = max(scores.values())
        # Candidate order is the deterministic tie breaker.
        prediction = next(c for c in case["candidates"] if scores[c] == best)
        margin = scores[case["answer"]] - max(v for c, v in scores.items() if c != case["answer"])
        if not math.isfinite(margin):
            raise ValueError(f"{scenario['id']}/{case['id']}: non-finite margin")
        case["fresh"] = {"prediction": prediction, "correct": prediction == case["answer"],
                         "margin": margin, "logprobs": scores,
                         "tied": sum(v == best for v in scores.values()) > 1}


def _chat(scenario: dict, model, tok, max_new_tokens: int) -> None:
    def reply(messages: list[dict], case: dict) -> dict:
        if any(marker in message["content"] for marker in SPECIALS for message in messages):
            raise ValueError(f"{scenario['id']}/{case['id']}: reserved chat marker in message")
        prompt = chat_prompt(tok, messages)
        if len(prompt) + max_new_tokens > model.cfg.block_size:
            raise ValueError(f"{scenario['id']}/{case['id']}: prompt and response budget exceed model context")
        prediction, ended = generate_reply(model, tok, prompt, max_new_tokens, temperature=0)
        return {"prediction": prediction, "correct": _normal(prediction) == _normal(case["answer"]), "ended": ended}

    cases = scenario["cases"]
    for case in cases:
        case["fresh"] = reply([{"role": "user", "content": _user(case)}], case)
    if not cases:
        return
    setup = cases[0]
    for case in cases[1:]:
        if "followup" not in case:
            continue
        for key, answer in (("generated", setup["fresh"]["prediction"]), ("gold", setup["answer"])):
            if key == "gold" and answer == setup["fresh"]["prediction"]:
                case[key] = case["generated"].copy()
                continue
            messages = [{"role": "user", "content": _user(setup)},
                        {"role": "assistant", "content": answer},
                        {"role": "user", "content": case["followup"]}]
            case[key] = reply(messages, case)


@torch.inference_mode()
def score_scenarios(scenarios, ckpt: Path, mode: str, batch_size: int,
                    max_new_tokens: int, device: str):
    """Yield copied scenarios with case results. Base scores sum suffix token log probabilities.

    Chat compares complete replies after case-folding and whitespace normalization. For
    followups, generated and gold histories differ only in the setup assistant reply.
    An overlength prompt raises ValueError; no sliding-window evidence loss is allowed.
    """
    import copy

    if mode not in ("base", "chat"):
        raise ValueError("mode must be base or chat")
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda or mps")
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be positive")
    if device != "auto" and not is_available(device):
        raise ValueError(f"device {device} is not available")
    path = ckpt / "checkpoints" / "last.ckpt" if ckpt.is_dir() else ckpt
    model = load_scoring_model(path, get_device() if device == "auto" else torch.device(device))
    if mode == "base":
        scorer = Scorer(model, batch_tokens=batch_size * model.cfg.block_size)
    else:
        tok = load_tokenizer(model.cfg)
    for item in scenarios:
        scenario = copy.deepcopy(item)
        ids = [case["id"] for case in scenario["cases"]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{scenario['id']}: duplicate case IDs")
        if mode == "base":
            _base(scenario, scorer, batch_size)
        else:
            _chat(scenario, model, tok, max_new_tokens)
        yield scenario
