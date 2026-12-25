"""A GPT-2-style Hugging Face causal language model (GPT-2 by default: a `transformer` with a tied `lm_head`) on the evaluation suite's text tasks, for comparison with our
checkpoints: the same items, prompts, scoring and reports as `eval`, with the model's own network and tokenizer behind
`evals.Scorer`. Left out: `val` (our corpus's validation split), `synth_copy` and `synth_loop` (their prompts are token ids
of our tokenizer). Accuracies and `bpb` (bits per UTF-8 byte) compare across tokenizers; a per-token `loss` does not.

The weights must already be in the Hub cache. `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` keeps the run off the network.
"""

from __future__ import annotations

import json
from itertools import pairwise

import torch
from config import ALL_TASKS, BaselineConfig, EvalConfig
from evaluation.evals import Scorer, run_task, summary_line

from zoo.utils.device import get_device

NOT_COMPARABLE = ("val", "synth_copy", "synth_loop")  # see the module docstring


class HFNet(torch.nn.Module):
    """A GPT-2 transformer, with its tied output matrix as `classifier_weight` (what `Scorer.nll_hits` reads)."""

    def __init__(self, model) -> None:
        super().__init__()
        self.transformer = model.transformer
        self.classifier_weight = model.lm_head.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.transformer(input_ids=ids, use_cache=False).last_hidden_state


def position_buckets(t: int) -> list[tuple[int, int]]:
    """The position ranges of `LitGPT.position_buckets`: 0-32, 32-64, 64-128, ... up to the window."""
    edges = [0] + [e for e in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if e < t] + [t]
    return list(pairwise(edges))


class HFScorer(Scorer):
    """`Scorer` over a Hugging Face causal LM: its hidden states, its tied output matrix and its tokenizer."""

    def __init__(self, model_id: str, batch_tokens: int, device: torch.device) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.net = HFNet(model).to(device).eval()
        self.device, self.bf16 = device, device.type == "cuda"
        self.dataset, self.corpus, self.root = "-", None, None  # no corpus of its own: --synth names the sets
        self.eot, self.bs, self.batch_tokens = self.tok.eos_token_id, model.config.n_positions, batch_tokens
        self.rows = max(256, (1 << 26) // model.config.vocab_size)  # as `Scorer`: logits held at a time
        self.buckets = position_buckets(self.bs)
        self.cfg = self.root = None  # only `val` reads them, and it is left out

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text)


def run_baseline(cfg: BaselineConfig) -> None:
    if cfg.synth is None:
        raise SystemExit("give --synth <directory of the synthetic sets> (`cli.py synth` writes them)")
    tasks = cfg.tasks or tuple(t for t in ALL_TASKS if t not in NOT_COMPARABLE)
    if bad := [t for t in tasks if t in NOT_COMPARABLE]:
        raise SystemExit(f"{', '.join(bad)} need our tokenizer or corpus: leave them out")
    sc = HFScorer(cfg.model, cfg.batch_tokens, get_device())
    ev = EvalConfig(ckpts=(), tasks=tasks, limit=cfg.limit, limit_tokens=cfg.limit_tokens, pg19_chars=cfg.pg19_chars, batch_tokens=cfg.batch_tokens, synth=cfg.synth)
    print(f"{cfg.model}: window {sc.bs}, {len(tasks)} tasks, limit {cfg.limit or 'none'}", flush=True)
    report = {"model": cfg.model, "limit": cfg.limit, "limit_tokens": cfg.limit_tokens, "tasks": {}}
    for task in tasks:
        report["tasks"][task] = run_task(sc, task, ev)
        print(summary_line(task, report["tasks"][task]), flush=True)
        cfg.out.write_text(json.dumps(report, indent=2, default=float))  # saved after each task, so a stop keeps the finished ones
    print(f"wrote {cfg.out}")
