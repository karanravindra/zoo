"""Scores a checkpoint with EleutherAI's lm-evaluation-harness: `ScorerLM` is `evals.Scorer` behind the harness's `LM` interface, so its tasks and metrics run on our fused scoring path.

The harness hands over (context, continuation) strings; `TemplateLM` encodes each pair as the harness defines it (trailing spaces of the context move to the continuation, the end-of-text id conditions an empty
context) and calls `_loglikelihood_tokens`, which is one `Scorer.score`. Only the log-likelihood requests (multiple choice, LAMBADA, BLiMP) are served: rolling log-likelihood and generation are not.

lm_eval is the `gpt` dependency group: `uv run --group gpt cli.py eval --harness official ...`. `run_official` is what that flag calls."""

import math
import os
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from zoo.paths import DATA_ROOT

# The harness caches the requests it builds from a task's documents (BLiMP's 33.5k take 55 s) in a folder it reads at import: on the big disk, not in the venv, and per release, since its cache key does not hold the
# version and a release that changes a prompt must not reuse the old requests.
try:
    os.environ.setdefault("LM_HARNESS_CACHE_PATH", str(DATA_ROOT / "lm_eval_cache" / version("lm_eval")))
except PackageNotFoundError:
    pass

from lm_eval.api.model import TemplateLM  # noqa: E402

from evaluation.evals import Scorer, cached, se  # noqa: E402

OFFICIAL = {  # our task: (the harness's task, its folder under lm_eval/tasks): the tasks scored by log-likelihood that both suites have
    "hellaswag": ("hellaswag", "hellaswag"),
    "piqa": ("piqa", "piqa"),
    "sciq": ("sciq", "sciq"),
    "lambada": ("lambada_openai", "lambada"),
    "arc_easy": ("arc_easy", "arc"),
    "arc_challenge": ("arc_challenge", "arc"),
    "winogrande": ("winogrande", "winogrande"),
    "blimp": ("blimp", "blimp"),
}


class ScorerLM(TemplateLM):
    backend = "causal"

    def __init__(self, scorer: Scorer, batch_size: int = 1, add_bos: bool = True) -> None:
        super().__init__()
        self.scorer = scorer
        self._batch_size = batch_size
        self.add_bos = add_bos  # every context starts with the end-of-text token, as each document does in the training corpus (and as `evals.py` scores): HFLM's `add_bos_token`
        self.seconds = {"encode": 0.0, "score": 0.0}  # time spent inside the model, to tell it from the harness's own

    @property
    def eot_token_id(self) -> int:
        return self.scorer.eot

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs) -> list[int]:
        start = time.perf_counter()
        ids = self.scorer.encode(string)
        self.seconds["encode"] += time.perf_counter() - start
        return ids

    def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, **kwargs) -> list[tuple[float, bool]]:
        start = time.perf_counter()
        eot = self.scorer.eot
        ctxs = [ctx if not self.add_bos or ctx[:1] == [eot] else [eot, *ctx] for _, ctx, _ in requests]
        logprobs, greedy = self.scorer.score(ctxs, [cont for _, _, cont in requests], "harness")
        self.seconds["score"] += time.perf_counter() - start
        return [(float(lp), bool(ok)) for lp, ok in zip(logprobs, greedy)]

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> list[float]:
        raise NotImplementedError("only log-likelihood requests are served")

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        raise NotImplementedError("only log-likelihood requests are served")


def official_version() -> str:
    try:
        return f"lm-eval {version('lm_eval')}"
    except PackageNotFoundError:
        raise SystemExit("--harness official needs lm-evaluation-harness: run with `uv run --group gpt cli.py eval ...`") from None


def run_official(sc: Scorer, tasks: list[str], limit: int, add_bos: bool = False) -> dict[str, dict]:
    """The `OFFICIAL` tasks among `tasks` scored by lm-evaluation-harness on `sc`, as result dicts shaped like ours (n, acc, acc_se, acc_norm, ..., blimp paradigms). `limit` (0: all) is per task,
    per paradigm for blimp, as ours, except for LAMBADA, which is always scored in full, as ours: the harness takes one limit per `evaluate` call, so with a limit LAMBADA gets a call of its own."""
    lm = ScorerLM(sc, add_bos=add_bos)
    rest = [t for t in tasks if t != "lambada"] if limit else tasks
    results = evaluate_official(lm, rest, limit) if rest else {}
    if rest != tasks:
        results |= evaluate_official(lm, ["lambada"], 0)
    return results


def evaluate_official(lm: ScorerLM, tasks: list[str], limit: int) -> dict[str, dict]:
    """One `evaluate` call: the harness hands all the tasks' requests to the model together. Only the folders of the tasks asked for are indexed (all 228 take 6 s)."""
    import lm_eval
    from lm_eval.tasks import TaskManager, get_task_dict

    names = [OFFICIAL[t][0] for t in tasks]

    def build():
        root = Path(lm_eval.__file__).parent / "tasks"
        manager = TaskManager(include_path=[root / folder for folder in dict.fromkeys(OFFICIAL[t][1] for t in tasks)], include_defaults=False)
        return get_task_dict(names, manager)

    out = lm_eval.evaluate(lm, cached(("lm_eval_tasks", tuple(names)), build), limit=limit or None, cache_requests=True, bootstrap_iters=0, log_samples=False)
    label = official_version()
    results = {}
    for task, name in zip(tasks, names):
        r = out["results"][name]
        n = sum(v["effective"] for k, v in out["n-samples"].items() if k == name or (task == "blimp" and k.startswith("blimp_")))
        acc = float(r["acc,none"])
        result = {"n": n, "acc": acc, "acc_se": se(acc, n), "harness": label}
        if "acc_norm,none" in r:
            result["acc_norm"] = float(r["acc_norm,none"])
            result["acc_norm_se"] = se(result["acc_norm"], n)
        if "perplexity,none" in r:  # LAMBADA: the harness reports the perplexity of the last word
            result["ppl"] = float(r["perplexity,none"])
            result["loss"] = math.log(result["ppl"])
        if task == "blimp":
            result["paradigms"] = {k.removeprefix("blimp_"): float(v["acc,none"]) for k, v in out["results"].items() if k.startswith("blimp_")}
        results[task] = result
    return results
