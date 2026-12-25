"""The evaluation suite: loss sets in bits per byte, and zero-shot multiple choice scored by log-likelihood.

Loss sets (windows of `block_size` tokens, exactly as `val/loss` is measured, documents joined by end-of-text):
  val        the corpus's own validation split, in full; for FineWeb-Edu also sliced by URL domain, edu score and
             document length (needs `prepare-evals`: the shards hold no metadata), and by position in the window
  wikitext   WikiText-2/103 test (the same text), detokenized
  pg19       the middle of each of the 100 PG-19 test books: book-length text
Likelihood sets (a prompt, then each answer as its continuation, all behind an end-of-text token, as a document starts):
  blimp      grammar: is the good sentence more likely than the bad one? overall, per phenomenon and per paradigm
  arc_easy, arc_challenge, mmlu (as cloze: the answer text, not its letter), hellaswag, piqa, sciq
  copa, winogrande, story_cloze   commonsense and discourse: the cause or effect, the referent, the ending of a five-sentence story
  cbt_cn, cbt_ne   Children's Book Test: which of 10 words fills the blank in the 21st sentence of a story (common nouns, named entities)
  lama       facts (LAMA T-REx): which of 10 objects completes "<subject> is located in ...", per relation
  lambada    the last word of a passage: greedy accuracy, and perplexity of the word
Synthetic sets (`cli.py synth` builds them from the validation split, with SHA-256s that every read checks; see synth.py):
  synth_kv          a value stated about one of three people, recalled after a filler of 0 to 1,536 tokens: by distance
  synth_copy        a random token sequence, then its first k tokens again: the token that follows, by sequence length
  synth_fact        twenty common facts (capitals, symbols, young animals), four candidates each: a sanity floor
  synth_repetition  bits per token of a sentence after 1 to 5 copies of itself, against a control sentence: the copy gain
  synth_loop        greedy continuations of 128 tokens: repeated 4-grams, distinct bigrams, the share that loop
  synth_lambada     the last word of a passage whose previous occurrence is far back: by distance, in words

Every set reports what it can of `loss` (nats per token), `bpb` (bits per UTF-8 byte: comparable across tokenizers),
`acc`. For a multiple-choice set `acc` picks the answer with the highest total log-probability and `acc_norm` the
highest per byte of answer (the lm-evaluation-harness conventions); `bpb` is that of the correct answer (it moves
smoothly while accuracy is still at chance); `chance` is the accuracy of guessing. A standard error `<acc>_se` (the
binomial one) comes with every accuracy: a model's accuracy on n items is only known to that much.

`prepare_evals` downloads what the Hub has and the HF cache lacks; `run_eval` then needs no network.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import chain
from pathlib import Path
from urllib.parse import urlparse

import gigatoken as gt
import numpy as np
import torch
import torch.nn.functional as F
from config import ALL_TASKS, EvalConfig, PrepareEvalsConfig
from data import SPECIALS, corpus_root, load_meta, load_tokenizer, raw_dir, tokens_dir, val_window_ids
from evaluation import synth
from filelock import FileLock
from loading import load_scoring_model
from tqdm import tqdm

from zoo.artifacts import write_json
from zoo.data.text import Shards
from zoo.utils.device import get_device

LN2 = math.log(2)
PROJECT = "gpt"

# Evaluation sets that are files of a Hub dataset repo (read with pyarrow; hf_hub_download caches them in HF_HOME).
HUB_FILES = {
    "wikitext": ("EleutherAI/wikitext_document_level", "wikitext-2-raw-v1/wikitext-2-raw-v1-test.parquet"),  # 60 articles; WikiText-103's test is the same text
    "pg19": ("emozilla/pg19-test", "data/test-00000-of-00001-29a571947c0b5ccc.parquet"),  # the 100 test books
    "mmlu": ("cais/mmlu", "all/test-00000-of-00001.parquet"),  # 14,042 questions in 57 subjects
    "story_cloze": ("juletxara/xstory_cloze", ["spring2016.val.en.tsv.split_20_80_eval.tsv", "spring2016.val.en.tsv.split_20_80_train.tsv"]),  # StoryCloze 2016 validation (1,871 stories), as two files of a 80/20 split
    "lama": ("manuelberger/lama-trex", ["data/train-00000-of-00002-fd8eaeb382103c07.parquet", "data/train-00001-of-00002-1809876b715277aa.parquet"]),  # LAMA T-REx: 1.3M evidence sentences of the facts, 116 MB
}
# Evaluation sets that load through `datasets`: (repo, config, split).
HF_DATASETS = {
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "hellaswag": ("Rowan/hellaswag", None, "validation"),
    "piqa": ("baber/piqa", None, "validation"),
    "sciq": ("allenai/sciq", None, "test"),
    "lambada": ("EleutherAI/lambada_openai", "en", "test"),
    "copa": ("aps/super_glue", "copa", "train+validation"),  # 500 items: zero-shot, so the 400 training ones are as good as the 100 validation ones, with a standard error of 2% instead of 5%
    "winogrande": ("allenai/winogrande", "winogrande_xl", "validation"),
    "cbt_cn": ("cam-cst/cbt", "CN", "test"),
    "cbt_ne": ("cam-cst/cbt", "NE", "test"),
}
CBT_ITEMS = 1000  # CBT items scored per set, evenly spaced over the test split: each has 10 candidates behind a 20-sentence story, so all 2,500 would cost more than the rest of the suite
LAMA_PER_RELATION = 100  # facts per relation (41 relations, in a seeded order), so that no relation dominates
LAMA_CANDIDATES = 10  # the object and up to 9 others of the same relation
BLIMP = """adjunct_island anaphor_gender_agreement anaphor_number_agreement animate_subject_passive animate_subject_trans causative
complex_NP_island coordinate_structure_constraint_complex_left_branch coordinate_structure_constraint_object_extraction
determiner_noun_agreement_1 determiner_noun_agreement_2 determiner_noun_agreement_irregular_1 determiner_noun_agreement_irregular_2
determiner_noun_agreement_with_adj_2 determiner_noun_agreement_with_adjective_1 determiner_noun_agreement_with_adj_irregular_1
determiner_noun_agreement_with_adj_irregular_2 distractor_agreement_relational_noun distractor_agreement_relative_clause drop_argument
ellipsis_n_bar_1 ellipsis_n_bar_2 existential_there_object_raising existential_there_quantifiers_1 existential_there_quantifiers_2
existential_there_subject_raising expletive_it_object_raising inchoative intransitive irregular_past_participle_adjectives
irregular_past_participle_verbs irregular_plural_subject_verb_agreement_1 irregular_plural_subject_verb_agreement_2
left_branch_island_echo_question left_branch_island_simple_question matrix_question_npi_licensor_present npi_present_1 npi_present_2
only_npi_licensor_present only_npi_scope passive_1 passive_2 principle_A_case_1 principle_A_case_2 principle_A_c_command
principle_A_domain_1 principle_A_domain_2 principle_A_domain_3 principle_A_reconstruction regular_plural_subject_verb_agreement_1
regular_plural_subject_verb_agreement_2 sentential_negation_npi_licensor_present sentential_negation_npi_scope sentential_subject_island
superlative_quantifiers_1 superlative_quantifiers_2 tough_vs_raising_1 tough_vs_raising_2 transitive wh_island wh_questions_object_gap
wh_questions_subject_gap wh_questions_subject_gap_long_distance wh_vs_that_no_gap wh_vs_that_no_gap_long_distance wh_vs_that_with_gap
wh_vs_that_with_gap_long_distance""".split()  # the 67 paradigms, 1,000 pairs each, in 12 phenomena

LENGTH_EDGES = (256, 512, 1024, 2048)  # document lengths (tokens) that the validation slices split at
LENGTH_NAMES = ("lt256", "256-512", "512-1k", "1k-2k", "ge2k")
DOMAIN_NAMES = ("wikipedia", "edu", "gov", "org", "com", "net", "other")


# --- fetching ---------------------------------------------------------------------------------------------------------


_CACHE: dict = {}


_LOCKS: dict = {}
_LOCKS_GUARD = threading.Lock()


def cached(key: tuple, build):
    """What `build()` returns, built once per process: the models of one `eval` call share the datasets and their encodings (never changed by a task). A key is built by one
    thread at a time, so `prepare_tasks` can fill the cache while the GPU scores another task, and whoever needs a key being built waits for it."""
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.Lock())
    with lock:
        if key not in _CACHE:
            _CACHE[key] = build()
    return _CACHE[key]


def hub_files(task: str, *, download: bool = False) -> list[Path]:
    """The local paths of the Hub files of `HUB_FILES` (downloaded to the HF cache first when `download`)."""
    from huggingface_hub import hf_hub_download

    repo, names = HUB_FILES[task]
    paths = []
    for name in [names] if isinstance(names, str) else names:
        try:
            paths.append(Path(hf_hub_download(repo, name, repo_type="dataset", local_files_only=not download)))
        except Exception as e:  # not cached: LocalEntryNotFoundError, whose module has moved between versions
            if download:
                raise
            raise SystemExit(f"{task} ({repo}) is not in the HF cache: run `uv run projects/gpt/cli.py prepare-evals` first ({type(e).__name__})") from None
    return paths


def hub_file(task: str, *, download: bool = False) -> Path:
    return hub_files(task, download=download)[0]


def read_parquet(path: Path, columns: list[str] | None = None) -> dict[str, list]:
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=columns).to_pydict()


class ArrowRows:
    """One Arrow table with the parts of a `datasets.Dataset` the evals use: `len`, iteration over the rows as dicts, `["column"]` as a list and `select(indices)`."""

    def __init__(self, table):
        self.table = table

    def __len__(self) -> int:
        return self.table.num_rows

    def __iter__(self):
        return iter(self.table.to_pylist())

    def __getitem__(self, column: str) -> list:
        return self.table[column].to_pylist()

    def select(self, indices) -> "ArrowRows":
        return ArrowRows(self.table.take(list(indices)))


def hf_dataset(task: str, config: str | None = None):
    """The split of a Hugging Face dataset, read straight from the Arrow file in the `datasets` cache when exactly one is there (`load_dataset` takes 0.4-0.9 s a call, and importing `datasets` another half second, per process),
    else through `load_dataset`."""
    repo, cfg, split = HF_DATASETS[task] if task in HF_DATASETS else ("nyu-mll/blimp", config, "train")
    if "+" not in split:
        import os

        import pyarrow as pa

        home = os.environ.get("HF_DATASETS_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "datasets")
        org, name = repo.split("/")
        files = list((Path(home) / f"{org}___{name}" / (cfg or "default")).glob(f"0.0.0/*/{name}-{split}.arrow"))
        if len(files) == 1:
            try:
                with pa.memory_map(str(files[0])) as source:
                    return ArrowRows(pa.ipc.open_stream(source).read_all())
            except (OSError, pa.ArrowException):
                pass
    from datasets import load_dataset

    return load_dataset(repo, cfg, split=split)


def domain_group(netloc: str) -> str:
    """A coarse source of a web document, from its host."""
    host = netloc.lower().split(":")[0].removeprefix("www.")
    if host.endswith("wikipedia.org"):
        return "wikipedia"
    if host.endswith(".edu") or ".edu." in host or ".ac." in host:
        return "edu"
    if host.endswith(".gov") or ".gov." in host:
        return "gov"
    return next((t for t in ("org", "com", "net") if host.endswith("." + t)), "other")


def prepare_evals(cfg: PrepareEvalsConfig) -> None:
    from datasets import load_dataset
    from prep.prepare import SOURCES, load_raw_meta

    for task in HUB_FILES:
        print(f"{task}: {', '.join(map(str, hub_files(task, download=True)))}")
    for task in HF_DATASETS:
        ds = hf_dataset(task)
        print(f"{task}: {len(ds):,} items")
    n = sum(len(hf_dataset("blimp", name)) for name in BLIMP)
    print(f"blimp: {n:,} pairs in {len(BLIMP)} paradigms")
    if not cfg.source:
        return

    # The validation documents of a source whose val split was held out of the training stream: the first `val_docs`
    # documents of it, filtered as `download` filters them. Their order is the order of the end-of-text delimiters in
    # the encoded validation shards, and their number of documents and bytes must equal what `download` recorded.
    source = SOURCES[cfg.source]
    meta = load_raw_meta(cfg.source)["validation"]
    if source.val_split is not None or source.render is not None:
        print(f"{cfg.source}: its validation documents are not the first of a plain text stream, so there are no URLs to slice by")
        return
    docs: dict[str, list] = {"domain": [], "score": [], "int_score": [], "bytes": []}
    stream = load_dataset(source.hub, source.name, split=source.split, streaming=True)
    for row in tqdm(stream, total=source.val_docs, desc="validation documents", disable=None):
        text = row[source.text]
        if len(text) < source.min_chars:
            continue
        for s in SPECIALS:
            text = text.replace(s, "")
        if not text.strip():
            continue
        docs["domain"].append(urlparse(row.get("url") or "").netloc.lower().removeprefix("www."))
        docs["score"].append(float(row.get("score", 0.0)))
        docs["int_score"].append(int(row.get("int_score", 0)))
        docs["bytes"].append(len(text.encode("utf-8")))
        if len(docs["bytes"]) == source.val_docs:
            break
    if len(docs["bytes"]) != meta["docs"] or sum(docs["bytes"]) != meta["bytes"]:
        raise SystemExit(f"the first {source.val_docs} documents of {source.hub} are not the source's validation split: {len(docs['bytes'])} documents, {sum(docs['bytes']):,} bytes against {meta['docs']} and {meta['bytes']:,}")
    path = raw_dir(cfg.source) / "validation" / "docs.json"
    write_json(path, docs)
    groups = defaultdict(int)
    for d in docs["domain"]:
        groups[domain_group(d)] += 1
    print(f"wrote {path}: {len(docs['bytes']):,} documents; by domain {dict(groups)}; by edu score {dict(sorted(defaultdict(int, {s: docs['int_score'].count(s) for s in set(docs['int_score'])}).items()))}")


# --- scoring ----------------------------------------------------------------------------------------------------------


class Scorer:
    """Runs a pretrained `LitGPT` over token streams and (context, continuation) pairs."""

    def __init__(self, module, batch_tokens: int) -> None:
        self.net, self.cfg = module.net.eval(), module.cfg
        self.source = next(iter(self.cfg.mix_weights))  # the corpus of the first source of the mix is the one `val` and the synthetic sets read
        self.root = self.corpus = corpus_root(self.cfg)
        self.dataset = f"{self.cfg.tokenizer}-{self.cfg.vocab_size}/{self.source}"
        self.buckets = module.position_buckets()
        self.tok = load_tokenizer(self.cfg)
        self.device = next(module.net.parameters()).device
        self.bf16 = self.device.type == "cuda" and "bf16" in self.cfg.precision
        self.eot, self.bs, self.batch_tokens = self.cfg.eot_id, self.cfg.block_size, batch_tokens
        self.rows = max(256, (1 << 26) // self.cfg.vocab_size)  # rows of logits (float32) held at a time: 256 MB
        self.fast = self.bf16  # the classifier as a bf16 tensor-core matmul and one fused pass (`nll.py`), as training's autocast computes it; float32 without CUDA bf16
        self.classifier16: torch.Tensor | None = None
        self.fused = False  # the norms were swapped for the fused kernel (on the first pass, once `fast` is settled)

    @property
    def ident(self) -> tuple:
        """What its encodings depend on: models with the same tokenizer share them."""
        return (self.cfg.tokenizer, self.cfg.vocab_size)

    def encode(self, text: str) -> list[int]:
        if "<|" in text:  # every special token has it: a text without cannot hold one
            text = self.strip_specials(text)
        return np.asarray(self.tok.encode(text)).tolist()

    def encode_many(self, texts: list[str]) -> list[list[int]]:
        """`encode` of each text, in one call of the tokenizer (a quarter of the time for BLiMP's 67,000 sentences)."""
        if type(self).encode is not Scorer.encode:  # a subclass with a tokenizer of its own
            return [self.encode(t) for t in texts]
        clean = [t if "<|" not in t else self.strip_specials(t) for t in texts]
        return self.tok.encode_batch_list(clean, parallel=False)  # a thread pool costs more than it saves on sentences

    @staticmethod
    def strip_specials(text: str) -> str:
        for s in SPECIALS:  # as `prepare` does, so that the text of a corpus never holds a special token
            text = text.replace(s, "")
        return text

    compiled = False  # `enable_compile` was called: every forward pass is padded to one of a few shapes
    SHAPES = (128, 256, 512, 1024)  # the widths (and block_size) a compiled network is run at: one compile each, where each new shape would recompile

    def enable_compile(self) -> None:
        """Compile the network (`--compile`): fused attention and MLP kernels instead of eager PyTorch, whose FlexAttention runs unfused (the full score
        matrix) outside `torch.compile`. `dynamic=False` recompiles for each new shape, so `width` and `hidden` pad every pass to a handful of them."""
        import torch._dynamo

        from zoo.training import compile_

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        compile_(self.net, cudagraphs=False)
        self.compiled = True

    def width(self, t: int) -> int:
        """The width a pass of `t` tokens is run at: `t` itself eagerly, the next of `SHAPES` (at most block_size) when compiled."""
        if not self.compiled:
            return t
        return next((w for w in (*self.SHAPES, self.bs) if t <= w <= self.bs), t)

    fast = False  # `HFScorer` scores in float32 as before

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        n, t = ids.shape
        if self.compiled:  # padded to `width` columns and to the rows a full batch of that width holds: zeros on the right and below change nothing above them (causal attention)
            w = self.width(t)
            rows = max(n, self.batch_tokens // w)
            ids = F.pad(ids, (0, w - t, 0, rows - n))
        if self.fast and not (self.fused or self.compiled):  # compiled, inductor fuses them itself
            from nll import fuse_norms

            fuse_norms(self.net)
            self.fused = True
        rope = nullcontext()
        if self.fast and not self.compiled:
            from nll import fused_rope

            rope = fused_rope()
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.bf16), rope:
            h = self.net(ids)[:n, :t]
        return h.to(torch.bfloat16) if self.fast else h.float()

    def nll_hits(self, h: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-entropy (nats) and top-1 correctness of the next-token predictions of hidden states `h` (N, dim) for targets `y` (N,)."""
        if self.fast:
            from nll import nll_hits as fused_nll_hits

            if self.classifier16 is None:
                self.classifier16 = self.net.classifier_weight.detach().to(torch.bfloat16)
            return fused_nll_hits(h, self.classifier16, y)
        w = self.net.classifier_weight
        nll = torch.empty(len(y), device=h.device)
        hit = torch.empty(len(y), dtype=torch.bool, device=h.device)
        for a in range(0, len(y), self.rows):
            logits = F.linear(h[a : a + self.rows], w).float()
            t = y[a : a + self.rows]
            nll[a : a + self.rows] = torch.logsumexp(logits, -1) - logits.gather(1, t[:, None])[:, 0]
            hit[a : a + self.rows] = logits.argmax(-1) == t
        return nll, hit

    @torch.inference_mode()
    def stream(self, tokens: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
        """Per-token cross-entropy and top-1 correctness over consecutive windows of block_size + 1 tokens (neighbours share
        one token, so every token but the first is a target once, as in training): (n * block_size,) arrays, target i is token i + 1."""
        bs = self.bs
        n = (len(tokens) - 1) // bs
        if n < 1:
            raise SystemExit(f"{label}: {len(tokens)} tokens are fewer than one window of {bs + 1}")
        per = max(1, self.batch_tokens // bs)
        ids = torch.from_numpy(np.ascontiguousarray(tokens[: n * bs + 1], dtype=np.int64)).to(self.device)
        windows = ids.unfold(0, bs + 1, bs)  # (n, bs + 1), a view: a window shares its first token with the last of the one before
        nll, hit = torch.empty(n * bs, device=self.device), torch.empty(n * bs, dtype=torch.bool, device=self.device)
        for a in tqdm(range(0, n, per), desc=label, leave=False, disable=None):  # nothing is copied back inside the loop, so the GPU queue stays full
            b = min(a + per, n)
            w = windows[a:b]
            nll[a * bs : b * bs], hit[a * bs : b * bs] = self.nll_hits(self.hidden(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
        return nll.cpu().numpy(), hit.cpu().numpy()

    def plan(self, ctxs: list[list[int]], conts: list[list[int]]) -> tuple:
        """The windows that score `conts` after `ctxs`, as numpy arrays: (items, flat tokens, window starts, window inputs, window of each target, its column, its id, window owners, targets
        per window, first target of each window). They depend on the texts, `block_size` and the end-of-text id and not on the weights, so models that share them share the plan."""
        bs = self.bs
        # One window per run of targets that share a forward pass: while the full prefix fits, all of an item's targets share one; each later target needs its own shifted context.
        seqs = [(c or [self.eot]) + k for c, k in zip(ctxs, conts)]
        lengths = np.fromiter(map(len, seqs), np.int64, len(seqs))
        starts = np.fromiter((len(c or [0]) for c in ctxs), np.int64, len(seqs))
        offsets = np.cumsum(lengths) - lengths
        flat = np.fromiter(chain.from_iterable(seqs), np.int64, int(lengths.sum()))
        has = np.fromiter((len(k) > 0 for k in conts), bool, len(seqs))  # an empty continuation has no target
        end = np.minimum(lengths, bs + 1)
        first = np.flatnonzero(has & (starts < end))
        first_rows = np.stack([first, offsets[first], offsets[first] + end[first], end[first] - starts[first], np.full(len(first), -1)])  # item, abs lo, abs hi, targets, order within the item
        first_target = np.maximum(starts, end)
        n_extra = np.where(has, np.maximum(lengths - first_target, 0), 0)
        owner_x = np.repeat(np.arange(len(seqs)), n_extra)
        target_x = np.repeat(first_target, n_extra) + np.arange(n_extra.sum()) - np.repeat(np.cumsum(n_extra) - n_extra, n_extra)  # position in the item's sequence
        extra_rows = np.stack([owner_x, offsets[owner_x] + target_x - bs, offsets[owner_x] + target_x + 1, np.ones(len(owner_x), np.int64), target_x])
        win = np.concatenate([first_rows, extra_rows], axis=1)
        win = win[:, np.lexsort((win[4], win[0]))]  # an item's windows in order, as they were listed one item at a time
        win = win[:, np.argsort(-(win[2] - win[1]), kind="stable")]  # longest first, ties in that order
        owner, lo, hi, count = win[0], win[1], win[2], win[3]
        n_in = hi - lo - 1  # inputs of a window
        n_win = len(owner)
        t_start = np.cumsum(count) - count  # its first target among all of them
        n_tgt = int(count.sum())
        win_of = np.repeat(np.arange(n_win), count)
        within = np.arange(n_tgt) - t_start[win_of]
        target_ids = flat[(hi - count)[win_of] + within]
        target_col = (n_in - count)[win_of] + within
        return len(seqs), flat, lo, n_in, win_of, target_col, target_ids, owner, count, t_start

    def shared_plan(self, ctxs: list[list[int]], conts: list[list[int]], plan_key: tuple | None) -> tuple:
        """`plan(ctxs, conts)`, built once per process for a `plan_key` (None: every time)."""
        return cached(("plan", plan_key, self.bs, self.eot), lambda: self.plan(ctxs, conts)) if plan_key is not None else self.plan(ctxs, conts)

    @torch.inference_mode()
    def score(self, ctxs: list[list[int]], conts: list[list[int]], label: str, plan_key: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Sum continuation log-probabilities, with up to block_size preceding tokens for each target; and whether every target is the top-1 prediction.
        `plan_key` (what `ctxs` and `conts` are a function of, as in `cached`) lets the models of one process share their windows."""
        if len(ctxs) != len(conts):
            raise ValueError("contexts and continuations must have the same length")
        bs, dev = self.bs, self.device
        n_items, flat, lo, n_in, win_of, target_col, target_ids, owner, count, t_start = self.shared_plan(ctxs, conts, plan_key)
        n_win = len(owner)
        g = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        flat_g, lo_g, n_in_g, win_g, col_g, y_g, owner_g = g(flat), g(lo), g(n_in), g(win_of), g(target_col), g(target_ids), g(owner[win_of])
        lp = torch.zeros(n_items, dtype=torch.float64, device=dev)
        miss = torch.zeros(n_items, dtype=torch.int32, device=dev)
        cols = torch.arange(max(bs, int(n_in.max(initial=1))), device=dev)
        i = 0
        with tqdm(total=n_win, desc=label, leave=False, disable=None) as bar:
            while i < n_win:
                width = self.width(int(n_in[i]))  # the longest of the batch, windows being sorted by length
                j = min(i + max(1, self.batch_tokens // width), n_win)
                col = cols[:width]
                ids = torch.where(col < n_in_g[i:j, None], flat_g[(lo_g[i:j, None] + col).clamp_(max=len(flat) - 1)], 0)
                h = self.hidden(ids)
                a, b = int(t_start[i]), int(t_start[j - 1] + count[j - 1])
                nll, hit = self.nll_hits(h[win_g[a:b] - i, col_g[a:b]], y_g[a:b])
                lp.index_add_(0, owner_g[a:b], -nll.double())
                miss.index_add_(0, owner_g[a:b], (~hit).int())
                bar.update(j - i)
                i = j
        return lp.cpu().numpy(), (miss == 0).cpu().numpy()


def se(acc: float, n: int) -> float:
    """The binomial standard error of an accuracy measured on n items."""
    return math.sqrt(acc * (1 - acc) / n)


# --- loss sets --------------------------------------------------------------------------------------------------------


def stream_report(sc: Scorer, nll: np.ndarray, hit: np.ndarray, tokens_per_byte: float) -> dict:
    """loss, bpb and top-1 accuracy over the whole stream, and by position in the window."""
    bs, n = sc.bs, len(nll) // sc.bs
    loss = float(nll.mean())
    report = {"tokens": len(nll), "loss": loss, "bpb": loss / LN2 * tokens_per_byte, "acc": float(hit.mean()), "pos": {}}
    m, k = nll.reshape(n, bs), hit.reshape(n, bs)
    for a, b in sc.buckets:
        pos_loss = float(m[:, a:b].mean())
        report["pos"][f"{a}-{b}"] = {"loss": pos_loss, "bpb": pos_loss / LN2 * tokens_per_byte, "acc": float(k[:, a:b].mean())}
    return report


def slice_report(nll: np.ndarray, hit: np.ndarray, tokens: np.ndarray, eot: int, docs: dict | None) -> dict:
    """The loss by slices of the validation documents: their length, and with `docs` (validation/docs.json) their domain and edu score.

    A document's tokens are its text and the end-of-text after it (the target the loss is also charged for), so the
    bytes of its text carry the delimiter's cost, as in `val/bpb`. The first document (whose first token is no target)
    and the last, if the last window cuts it, are left out."""
    n = len(nll)
    ends = np.flatnonzero(tokens[: n + 1] == eot)  # position of each document's end-of-text
    last = len(ends) - 1  # documents 1..last are whole
    pos = np.arange(1, n + 1)
    doc_of = np.searchsorted(ends, pos, side="left")  # the number of end-of-texts before a target: its document
    keep = (doc_of >= 1) & (doc_of <= last)
    length = np.diff(np.concatenate([[-1], ends]))  # tokens of each document, its end-of-text included
    by: dict[str, tuple[np.ndarray, tuple[str, ...]]] = {"length": (np.digitize(length, LENGTH_EDGES), LENGTH_NAMES)}
    nbytes = None
    if docs is not None:
        if len(docs["bytes"]) <= last:
            raise SystemExit(f"validation/docs.json has {len(docs['bytes'])} documents but the validation tokens have {last + 1}: run `prepare-evals` again")
        nbytes = np.array(docs["bytes"][: last + 1], dtype=float)
        by["domain"] = (np.array([DOMAIN_NAMES.index(domain_group(d)) for d in docs["domain"][: last + 1]]), DOMAIN_NAMES)
        scores = sorted(set(docs["int_score"]))
        by["edu"] = (np.array([scores.index(s) for s in docs["int_score"][: last + 1]]), tuple(f"edu{s}" for s in scores))
    out: dict[str, dict] = {}
    for key, (cat_doc, names) in by.items():
        cat_tok = cat_doc[doc_of[keep]]
        k = len(names)
        toks = np.bincount(cat_tok, minlength=k)
        nll_sum = np.bincount(cat_tok, weights=nll[keep], minlength=k)
        hits = np.bincount(cat_tok, weights=hit[keep].astype(float), minlength=k)
        doc_n = np.bincount(cat_doc[1 : last + 1], minlength=k)
        doc_bytes = np.bincount(cat_doc[1 : last + 1], weights=nbytes[1:] if nbytes is not None else None, minlength=k) if nbytes is not None else None
        out[key] = {}
        for i, name in enumerate(names):
            if toks[i] == 0:
                continue
            row = {"docs": int(doc_n[i]), "tokens": int(toks[i]), "loss": float(nll_sum[i] / toks[i]), "acc": float(hits[i] / toks[i])}
            if doc_bytes is not None:
                row["bpb"] = float(nll_sum[i] / LN2 / doc_bytes[i])
            out[key][name] = row
    return out


class HFScorer(Scorer):
    """The same `Scorer` interface over a Hugging Face causal LM, so every task runs unchanged on its tokenizer.

    The loss sets and likelihood sets are in bits per byte (or accuracy), which do not depend on the tokenizer: a model with
    a 50k-token vocabulary and ours with 4k are scored on the same bytes. The validation set is our corpus's validation
    split decoded back to text (lossless: its bytes match the corpus metadata) and re-tokenized."""

    def __init__(self, model_id: str, batch_tokens: int, block: int, corpus: Path) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).to(self.device).eval()
        head = self.model.get_output_embeddings()
        self.net = type("Head", (), {"classifier_weight": head.weight})()  # what `nll_hits` reads
        self.bf16 = self.device.type == "cuda"  # bf16 autocast, as our own models are scored
        self.eot = self.tokenizer.eos_token_id
        self.bs = min(block, getattr(self.model.config, "max_position_embeddings", block))
        self.batch_tokens = batch_tokens
        self.rows = max(256, (1 << 26) // head.weight.shape[0])
        edges = [0] + [e for e in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if e < self.bs] + [self.bs]
        self.buckets = list(zip(edges[:-1], edges[1:]))
        self.corpus = corpus  # the encoded corpus whose validation text and synthetic sets this model is scored on
        self.dataset = f"{corpus.parent.name}/{corpus.name}"
        self.source = corpus.name
        self.root = None  # no tokenizer of ours: synth_set's tokenizer check does not apply
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @property
    def ident(self) -> tuple:
        return ("hf", self.model_id)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text.replace(self.tokenizer.eos_token or "\0", ""), add_special_tokens=False)

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.bf16):
            return self.model.base_model(input_ids=ids).last_hidden_state.float()


def task_val_hf(sc: HFScorer, cfg: EvalConfig) -> dict:
    """Our corpus's validation split as text (documents split at the end-of-text), scored by an HF model."""
    root = sc.corpus
    meta = load_meta(root, "validation")
    tokens = np.asarray(Shards(root / "validation", meta=meta)[0 : meta["length"]])
    tok = gt.Tokenizer(root / "tokenizer.json")
    ends = np.flatnonzero(tokens == meta["eot_id"])
    docs = [tok.decode([int(t) for t in d[:-1]]).decode("utf-8") for d in np.split(tokens, ends + 1)[:-1]]
    if sum(len(d.encode("utf-8")) for d in docs) != meta["num_bytes"]:
        raise SystemExit("the decoded validation text does not have the corpus's byte count: its bits per byte would not be comparable")
    stream, tpb, _ = text_stream(sc, docs, cfg.limit_tokens)
    nll, hit = sc.stream(stream, "val")
    return stream_report(sc, nll, hit, tpb)


def task_val(sc: Scorer, cfg: EvalConfig) -> dict:
    meta = load_meta(sc.root, "validation")
    tokens = np.asarray(Shards(sc.root / "validation", meta=meta)[0 : meta["length"]])
    if cfg.limit_tokens:
        tokens = tokens[: cfg.limit_tokens + 1]
    nll, hit = sc.stream(tokens, "val")
    report = stream_report(sc, nll, hit, meta["length"] / meta["num_bytes"])
    if not cfg.limit_tokens:  # the windows that training's val/loss averages: the check that this is the same measurement
        report["loss_2m"] = float(nll.reshape(-1, sc.bs)[val_window_ids(len(nll) // sc.bs, sc.bs, sc.cfg.val_tokens)].mean())
    docs_path = raw_dir(sc.source) / "validation" / "docs.json"
    report["slices"] = slice_report(nll, hit, tokens, sc.eot, json.loads(docs_path.read_text()) if docs_path.exists() else None)
    return report


def text_stream(sc: Scorer, docs: list[str], limit_tokens: int, key: tuple | None = None) -> tuple[np.ndarray, float, float]:
    """The documents as one token stream (an end-of-text after each, as in the corpus shards), its tokens per byte, and
    the share of the documents' bytes it covers (1 unless `limit_tokens` cuts it). With a `key` for the documents, the stream is made once per tokenizer."""
    if key is not None:
        return cached(("stream", sc.ident, key, limit_tokens), lambda: text_stream(sc, docs, limit_tokens))
    ids: list[int] = []
    for d in docs:
        ids += sc.encode(d) + [sc.eot]
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    tokens = np.array(ids, dtype=np.int64)
    share = 1.0
    if limit_tokens:
        tokens = tokens[: limit_tokens + 1]
        share = len(tokens) / len(ids)
    return tokens, len(ids) / n_bytes, share


def wikitext_detokenizer(s: str) -> str:
    """Undoes WikiText's tokenization (spaces around punctuation, " @-@ ") as GPT-2 and lm-evaluation-harness do, so the text is prose again."""
    s = s.replace("s '", "s'")
    s = re.sub(r"/' [0-9]/", r"/'[0-9]/", s)
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    for p in (":", ";", ".", "!", "?", ","):
        s = s.replace(f" {p} ", f"{p} ")
    s = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", s)
    s = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", s)
    s = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", s)
    s = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', s)
    s = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", s)
    s = s.replace("= = = =", "====").replace("= = =", "===").replace("= =", "==")
    s = s.replace(" " + chr(176) + " ", chr(176)).replace(" \n", "\n").replace("\n ", "\n").replace(" N ", " 1 ").replace(" 's", "'s")
    return s


def wikitext_docs() -> list[str]:
    return cached(("wikitext",), lambda: [wikitext_detokenizer(p) for p in read_parquet(hub_file("wikitext"))["page"]])


def task_wikitext(sc: Scorer, cfg: EvalConfig) -> dict:
    docs = wikitext_docs()
    tokens, tpb, share = text_stream(sc, docs, cfg.limit_tokens, ("wikitext",))
    nll, hit = sc.stream(tokens, "wikitext")
    report = stream_report(sc, nll, hit, tpb)
    n_words = sum(len(d.split()) for d in docs) * share
    report["word_ppl"] = math.exp(report["loss"] * len(tokens) / n_words)  # per whitespace-separated word, the number papers quote for WikiText
    return report


def pg19_docs(chars: int) -> list[str]:
    docs = []
    for text in read_parquet(hub_file("pg19"))["text"]:
        if len(text) > chars:
            a = (len(text) - chars) // 2
            a = text.find(" ", a) + 1 or a  # start at a word
            text = text[a : a + chars]
        docs.append(text)
    return docs


def pg19_stream(sc: Scorer, cfg: EvalConfig):
    return text_stream(sc, cached(("pg19", cfg.pg19_chars), lambda: pg19_docs(cfg.pg19_chars)), cfg.limit_tokens, ("pg19", cfg.pg19_chars))


def task_pg19(sc: Scorer, cfg: EvalConfig) -> dict:
    tokens, tpb, _ = pg19_stream(sc, cfg)
    nll, hit = sc.stream(tokens, "pg19")
    return stream_report(sc, nll, hit, tpb)


# --- likelihood sets --------------------------------------------------------------------------------------------------


def hellaswag_clean(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def copa_items(rows) -> list:
    """lm-evaluation-harness COPA: the premise without its full stop, then "because" (cause) or "therefore" (effect), then the choice with a lower-case start."""
    lower = lambda s: s[:1].lower() + s[1:]
    return [(r["premise"].strip()[:-1] + {"cause": " because", "effect": " therefore"}[r["question"]], [lower(r["choice1"]), lower(r["choice2"])], int(r["label"]), "") for r in rows]


def winogrande_items(rows) -> list:
    """Partial scoring (as the harness does): the sentence up to the blank with each option put in is the context of the rest of the sentence, so the prompt is a list, one per answer."""
    items = []
    for r in rows:
        i = r["sentence"].index("_")
        rest = r["sentence"][i + 1 :].strip()
        items.append(([r["sentence"][:i].strip() + " " + r[o] for o in ("option1", "option2")], [rest, rest], int(r["answer"]) - 1, ""))
    return items


def story_cloze_items(rows) -> list:
    return [(" ".join(r[f"input_sentence_{i}"] for i in range(1, 5)), [r["sentence_quiz1"], r["sentence_quiz2"]], int(r["answer_right_ending"]) - 1, "") for r in rows]


def cbt_clean(text: str) -> str:
    """CBT is tokenized Penn-Treebank style ("do n't", "-LRB-", "` word ' ", " ."): put the text back together as it was written."""
    for a, b in (("-LRB- ", "("), (" -RRB-", ")"), ("-LSB- ", "["), (" -RSB-", "]"), ("-LCB- ", "{"), (" -RCB-", "}")):
        text = text.replace(a, b)
    text = re.sub(r"(?<!\S)`\s*", '"', text)  # an opening quote hugs the next word
    text = re.sub(r"\s+'(?!\S)", '"', text)  # a closing one the previous
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s+(n't|'s|'ll|'re|'ve|'d|'m)\b", r"\1", text)


def cbt_items(rows) -> list:
    """The story, then the 21st sentence once per candidate with the blank filled in: the whole sentence is scored (Radford et al., GPT-2)."""
    items = []
    for r in rows:
        question = cbt_clean(r["question"])
        items.append((cbt_clean(" ".join(r["sentences"])), [question.replace("XXXXX", o) for o in r["options"]], list(r["options"]).index(r["answer"]), ""))
    return items


def lama_items(facts: dict[str, list]) -> list:
    """LAMA T-REx facts as cloze: the relation's template with the subject and each candidate object put in, scored as a whole sentence behind nothing but the end-of-text token. One fact per (subject, relation, object) of the many evidence
    sentences, `LAMA_PER_RELATION` per relation in a seeded order; the candidates are the object and up to 9 others of the relation, seeded by it. The group is the relation: `acc_macro` averages over them."""
    seen, by_rel = set(), defaultdict(list)
    for sub_uri, rel, obj_uri, sub, obj, template in zip(*(facts[k] for k in ("sub_uri", "predicate_id", "obj_uri", "sub_label", "obj_label", "template"))):
        if sub and obj and template and (key := (sub_uri, rel, obj_uri)) not in seen:
            seen.add(key)
            by_rel[rel].append((sub, obj, template))
    items = []
    for rel, rows in sorted(by_rel.items()):
        rng = np.random.default_rng(int(hashlib.sha256(rel.encode()).hexdigest()[:8], 16))
        objects = sorted({o for _, o, _ in rows})
        if len(objects) < 2:  # a single candidate is always right: nothing to score
            continue
        for i in rng.permutation(len(rows))[:LAMA_PER_RELATION]:
            sub, obj, template = rows[i]
            others = [o for o in objects if o != obj]
            cands = [obj] + [others[j] for j in rng.permutation(len(others))[: LAMA_CANDIDATES - 1]]
            sentences = [re.sub(r"\s+([.,;:!?])$", r"\1", template.replace("[X]", sub).replace("[Y]", c)) for c in cands]
            items.append(("", sentences, 0, rel))
    order = np.random.default_rng(0).permutation(len(items))  # `--limit` takes a sample across the relations, not the first of them
    return [items[i] for i in order]


def load_mc(task: str, limit: int) -> list[tuple[str, list[str], int, str]]:
    """(prompt, answers, index of the correct answer, group) per item, in the lm-evaluation-harness formats."""
    if task == "mmlu":
        d = read_parquet(hub_file("mmlu"))
        items = [(f"Question: {q}\nAnswer:", list(c), a, s) for q, c, a, s in zip(d["question"], d["choices"], d["answer"], d["subject"])]
    elif task == "lama":
        cols = ["sub_uri", "predicate_id", "obj_uri", "sub_label", "obj_label", "template"]
        parts = [read_parquet(p, cols) for p in hub_files("lama")]
        items = lama_items({k: sum((p[k] for p in parts), []) for k in cols})
    elif task == "story_cloze":
        import csv

        rows = [r for p in hub_files("story_cloze") for r in csv.DictReader(p.open(encoding="utf-8"), delimiter="\t")]
        items = story_cloze_items(rows)
    else:
        ds = hf_dataset(task)
        if task.startswith("cbt"):
            ds = ds.select(np.linspace(0, len(ds) - 1, min(CBT_ITEMS, len(ds))).astype(int).tolist())  # evenly spaced: the split is in book order
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        if task in ("arc_easy", "arc_challenge"):
            items = [(f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]), "") for r in ds]
        elif task == "hellaswag":
            items = [(hellaswag_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()), [hellaswag_clean(e) for e in r["endings"]], int(r["label"]), "") for r in ds]
        elif task == "piqa":
            items = [(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"]), "") for r in ds]
        elif task == "copa":
            items = copa_items(ds)
        elif task == "winogrande":
            items = winogrande_items(ds)
        elif task.startswith("cbt"):
            items = cbt_items(ds)
        elif task == "sciq":
            items = [(f"{r['support'].lstrip()}\nQuestion: {r['question']}\nAnswer:".strip(), [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]], 3, "") for r in ds]
        else:
            raise ValueError(task)
    return items[:limit] if limit else items


def mc_encoded(sc: Scorer, task: str, limit: int) -> tuple[list, list, list, list, int]:
    """The items of a multiple-choice task that fit the window, and their contexts, continuations and answer sizes, encoded by `sc`'s tokenizer."""
    ctxs, conts, nbytes, items, skipped = [], [], [], [], 0
    for item in cached(("mc", task, limit), lambda: load_mc(task, limit)):
        prompt, answers, _, _ = item
        prompts = prompt if isinstance(prompt, list) else [prompt] * len(answers)  # Winogrande: a context per answer
        lead = " " if prompts[0] else ""  # a sentence scored from the end-of-text token alone (LAMA) starts as a document does
        cs = [[sc.eot] + sc.encode(p) for p in prompts]
        ks = [sc.encode(lead + a) for a in answers]
        if max(map(len, ks)) >= sc.bs:  # an answer as long as the window leaves no room for a context (PIQA has recipes of 300 tokens): no model of this window can score the item, so it is left out
            skipped += 1
            continue
        items.append(item)
        for a, c, k in zip(answers, cs, ks):
            ctxs.append(c)
            conts.append(k)
            nbytes.append(len((lead + a).encode("utf-8")))
    return ctxs, conts, nbytes, items, skipped


def task_mc(sc: Scorer, task: str, cfg: EvalConfig) -> dict:
    ctxs, conts, nbytes, items, skipped = cached(("mc_encoded", task, sc.ident, cfg.limit), lambda: mc_encoded(sc, task, cfg.limit))
    lp, _ = sc.score(ctxs, conts, task, ("mc_encoded", task, sc.ident, cfg.limit))
    nbytes = np.array(nbytes, dtype=float)
    hits, hits_norm, gold_nll, gold_bytes, chance = [], [], 0.0, 0.0, 0.0
    by_group: dict[str, list[bool]] = defaultdict(list)
    start = 0
    for _, answers, gold, group in items:
        k = len(answers)
        s, b = lp[start : start + k], nbytes[start : start + k]
        hits.append(int(np.argmax(s)) == gold)
        hits_norm.append(int(np.argmax(s / b)) == gold)
        gold_nll, gold_bytes, chance = gold_nll - s[gold], gold_bytes + b[gold], chance + 1 / k
        by_group[group].append(hits[-1])
        start += k
    n = len(items)
    acc, acc_norm = float(np.mean(hits)), float(np.mean(hits_norm))
    report = {"n": n, "skipped": skipped, "chance": chance / n, "acc": acc, "acc_se": se(acc, n), "acc_norm": acc_norm, "acc_norm_se": se(acc_norm, n), "bpb": float(gold_nll / LN2 / gold_bytes)}
    if len(by_group) > 1:  # mmlu: the 57 subjects; lama: the relations
        report["acc_macro"] = float(np.mean([np.mean(v) for v in by_group.values()]))
        report["subjects"] = {g: {"n": len(v), "acc": float(np.mean(v))} for g, v in sorted(by_group.items())}
    return report


BLIMP_COLUMNS = ["sentence_good", "sentence_bad", "linguistics_term", "UID"]


def blimp_pairs_cached(limit: int) -> list[tuple[str, str, str, str]] | None:
    """The BLiMP pairs read straight from the Arrow files of the `datasets` cache (67 `load_dataset` calls take 2 s, and importing it another), or None
    unless every paradigm has exactly one cached copy."""
    import os

    import pyarrow as pa

    home = os.environ.get("HF_DATASETS_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "datasets")
    root = Path(home) / "nyu-mll___blimp"
    pairs: list[tuple[str, str, str, str]] = []
    for name in BLIMP:
        files = list(root.glob(f"{name}/0.0.0/*/blimp-train.arrow"))
        if len(files) != 1:
            return None
        try:
            with pa.memory_map(str(files[0])) as source:
                table = pa.ipc.open_stream(source).read_all()
            cols = table.slice(0, min(limit, table.num_rows) if limit else table.num_rows).select(BLIMP_COLUMNS).to_pydict()
        except (OSError, pa.ArrowException, KeyError):
            return None
        pairs += zip(*(cols[c] for c in BLIMP_COLUMNS))
    return pairs


def blimp_pairs(limit: int) -> list[tuple[str, str, str, str]]:
    pairs = blimp_pairs_cached(limit)
    if pairs is not None:
        return pairs
    pairs = []
    for name in tqdm(BLIMP, desc="blimp: load", leave=False, disable=None):
        ds = hf_dataset("blimp", name)
        ds = ds.select(range(min(limit, len(ds)))) if limit else ds
        pairs += [(r["sentence_good"], r["sentence_bad"], r["linguistics_term"], r["UID"]) for r in ds]
    return pairs


def blimp_encoded(sc: Scorer, pairs: list) -> list[list[int]]:
    return sc.encode_many([text for good, bad, _, _ in pairs for text in (good, bad)])  # good, bad, good, bad, ...


def blimp_data(sc: Scorer, cfg: EvalConfig):
    pairs = cached(("blimp", cfg.limit), lambda: blimp_pairs(cfg.limit))
    return pairs, cached(("blimp_encoded", sc.ident, cfg.limit), lambda: blimp_encoded(sc, pairs))


def task_blimp(sc: Scorer, cfg: EvalConfig) -> dict:
    pairs, conts = blimp_data(sc, cfg)
    ctxs = [[sc.eot]] * len(conts)
    lp, _ = sc.score(ctxs, conts, "blimp", ("blimp_encoded", sc.ident, cfg.limit))
    ok = lp[0::2] > lp[1::2]  # a tie is a miss
    groups: dict[str, dict[str, list[bool]]] = {"terms": defaultdict(list), "paradigms": defaultdict(list)}
    for (_, _, term, uid), o in zip(pairs, ok):
        groups["terms"][term].append(bool(o))
        groups["paradigms"][uid].append(bool(o))
    acc = float(ok.mean())
    report = {"n": len(pairs), "chance": 0.5, "acc": acc, "acc_se": se(acc, len(pairs))}
    for key, g in groups.items():
        report[key] = {name: {"n": len(v), "acc": float(np.mean(v))} for name, v in sorted(g.items())}
    return report


def lambada_encoded(sc: Scorer, texts: list[str]) -> tuple[list, list]:
    ctxs, conts = [], []
    for t in texts:
        head, _, word = t.rpartition(" ")
        ctxs.append([sc.eot] + sc.encode(head))
        conts.append(sc.encode(" " + word))
    return ctxs, conts


def lambada_data(sc: Scorer, cfg: EvalConfig):
    """All 5,153 passages whatever `cfg.limit`: LAMBADA is the signal runs are compared by, so a quick check scores it in full too (it costs about a second)."""
    texts = cached(("lambada",), lambda: hf_dataset("lambada")["text"])
    return (texts, *cached(("lambada_encoded", sc.ident), lambda: lambada_encoded(sc, texts)))


def task_lambada(sc: Scorer, cfg: EvalConfig) -> dict:
    texts, ctxs, conts = lambada_data(sc, cfg)
    lp, ok = sc.score(ctxs, conts, "lambada", ("lambada_encoded", sc.ident))
    acc = float(ok.mean())
    return {"n": len(texts), "acc": acc, "acc_se": se(acc, len(texts)), "ppl": float(np.exp(-lp.mean())), "loss": float(-lp.mean())}


# --- synthetic sets (synth.py) -----------------------------------------------------------------------------------------


def synth_set(sc: Scorer, task: str, cfg: EvalConfig) -> tuple[list[dict], str]:
    """The items of one synthetic set (the first `limit` of them: the sets are shuffled), checked against the manifest. The
    sets hold token ids and were built with one tokenizer, so the tokenizer this scorer uses must be that one."""
    root = cfg.synth or sc.corpus / "synthetic"
    items, digest = synth.read(root, task, "uv run projects/gpt/cli.py synth")
    built_with = json.loads((root / "manifest.json").read_text())["tokenizer_sha256"]
    if (path := tokenizer_file(sc)) is not None and hashlib.sha256(path.read_bytes()).hexdigest() != built_with:
        raise SystemExit(f"{task} in {root} was built with another tokenizer than {path}: run `uv run projects/gpt/cli.py synth` for this corpus")
    if not items:
        raise SystemExit(f"{task} in {root} has no items")
    return (items[: cfg.limit] if cfg.limit else items), digest


def tokenizer_file(sc: Scorer) -> Path | None:
    """The tokenizer file of the scorer's corpus; None for a scorer with a tokenizer of its own, such as a Hugging Face model."""
    return None if sc.root is None else sc.root / "tokenizer.json"


def task_synth_mc(sc: Scorer, task: str, cfg: EvalConfig) -> dict:
    """Multiple choice by total log-probability: kv, copy and fact. An item whose prompt and longest candidate do not fit this
    model's window is skipped and counted, rather than scored on a truncated context."""
    items, digest = synth_set(sc, task, cfg)
    ctxs, conts, keys, skipped = [], [], [], 0
    for it in items:
        if "prompt_ids" in it:
            ctx, answers = [sc.eot, *it["prompt_ids"]], [list(a) for a in it["candidate_ids"]]
        else:
            ctx, answers = [sc.eot, *sc.encode(it["prompt"])], [sc.encode(a) for a in it["candidates"]]
        if not synth.fits(sc.bs, len(ctx) - 1, [len(a) for a in answers]):
            skipped += 1
            continue
        keys.append((len(conts), len(answers), it["gold"], it["meta"]["bucket"]))
        ctxs += [ctx] * len(answers)
        conts += answers
    if not keys:
        raise SystemExit(f"{task}: no item fits a window of {sc.bs} tokens")
    lp, _ = sc.score(ctxs, conts, task)
    hits, chance, by = [], 0.0, defaultdict(list)
    for start, k, gold, bucket in keys:
        hit = int(np.argmax(lp[start : start + k])) == gold
        hits.append(hit)
        chance += 1 / k
        by[bucket].append(hit)
    n = len(hits)
    acc = float(np.mean(hits))
    return {
        "n": n, "skipped": skipped, "chance": chance / n, "acc": acc, "acc_se": se(acc, n), "set_sha256": digest,
        "buckets": {b: {"n": len(v), "acc": float(np.mean(v))} for b, v in sorted(by.items())},
    }


def task_synth_lambada(sc: Scorer, cfg: EvalConfig) -> dict:
    """The target word, greedily (every token the argmax), and its perplexity; by the distance to its earlier occurrence."""
    items, digest = synth_set(sc, "synth_lambada", cfg)
    ctxs, conts, buckets, skipped = [], [], [], 0
    for it in items:
        ctx, cont = [sc.eot, *sc.encode(it["prompt"])], sc.encode(it["candidates"][it["gold"]])
        if not synth.fits(sc.bs, len(ctx) - 1, [len(cont)]):
            skipped += 1
            continue
        ctxs.append(ctx)
        conts.append(cont)
        buckets.append(it["meta"]["bucket"])
    if not ctxs:
        raise SystemExit(f"synth_lambada: no item fits a window of {sc.bs} tokens")
    lp, ok = sc.score(ctxs, conts, "synth_lambada")
    by = defaultdict(list)
    for b, hit, nll in zip(buckets, ok, -lp):
        by[b].append((bool(hit), float(nll)))
    n, acc = len(ok), float(ok.mean())
    return {
        "n": n, "skipped": skipped, "acc": acc, "acc_se": se(acc, n), "ppl": float(np.exp(-lp.mean())), "set_sha256": digest,
        "buckets": {b: {"n": len(v), "acc": float(np.mean([h for h, _ in v])), "ppl": float(np.exp(np.mean([x for _, x in v])))} for b, v in sorted(by.items())},
    }


def task_synth_repetition(sc: Scorer, cfg: EvalConfig) -> dict:
    """How much copies of a sentence help predict it: bits per token after a control sentence (0 copies) minus bits per token
    after 1..COPIES copies of itself, averaged over the copies, with a standard error over the items."""
    items, digest = synth_set(sc, "synth_repetition", cfg)
    ctxs, conts, lengths, skipped = [], [], [], 0
    for it in items:
        cont = sc.encode(" " + it["sentence"])
        texts = [it["control"]] + [" ".join([it["sentence"]] * k) for k in range(1, synth.COPIES + 1)]
        cs = [[sc.eot, *sc.encode(t)] for t in texts]
        if not all(synth.fits(sc.bs, len(c) - 1, [len(cont)]) for c in cs):
            skipped += 1
            continue
        lengths.append(len(cont))
        ctxs += cs
        conts += [cont] * len(cs)
    if not lengths:
        raise SystemExit(f"synth_repetition: no item fits a window of {sc.bs} tokens")
    lp, _ = sc.score(ctxs, conts, "synth_repetition")
    bits = -lp.reshape(len(lengths), synth.COPIES + 1) / LN2 / np.array(lengths, dtype=float)[:, None]
    gain = bits[:, :1] - bits[:, 1:]  # per copy count: bits per token saved against the control
    item_gain = gain.mean(axis=1)
    n = len(lengths)
    return {
        "n": n, "skipped": skipped, "gain_bits": float(item_gain.mean()),
        "gain_bits_se": float(item_gain.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "base_bits": float(bits[:, 0].mean()), "copy_bits": float(bits[:, -1].mean()),
        "gain_by_copies": {str(k): float(gain[:, k - 1].mean()) for k in range(1, synth.COPIES + 1)}, "set_sha256": digest,
    }


def task_synth_loop(sc: Scorer, cfg: EvalConfig) -> dict:
    """Greedy continuations of validation prompts: how often they repeat 4-grams, how many distinct bigrams they hold, and
    how often their last 32 tokens occurred earlier in them (a loop)."""
    items, digest = synth_set(sc, "synth_loop", cfg)
    prompts = torch.tensor([it["prompt_ids"] for it in items], device=sc.device)
    with torch.inference_mode(), torch.autocast(sc.device.type, torch.bfloat16, enabled=sc.bf16):
        out = sc.net.generate(prompts, synth.LOOP_NEW_TOKENS, 0.0)
    rows = out[:, prompts.shape[1] :].tolist()
    stats = np.array([synth.repetition_stats(r) for r in rows])
    loops = np.array([synth.looped(r) for r in rows], dtype=float)
    n, rep4, loop = len(rows), stats[:, 0], float(loops.mean())
    return {
        "n": n, "new_tokens": synth.LOOP_NEW_TOKENS, "rep4": float(rep4.mean()), "rep4_se": float(rep4.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "distinct2": float(stats[:, 1].mean()), "looped": loop, "looped_se": se(loop, n), "set_sha256": digest,
    }


# --- running ----------------------------------------------------------------------------------------------------------


def prepare_task(sc: Scorer, task: str, cfg: EvalConfig) -> None:
    """Builds into the cache the texts, encodings and datasets `run_task` will ask for, without touching the GPU. A failure is left for `run_task` to meet and report."""
    try:
        match task:
            case "wikitext":
                text_stream(sc, wikitext_docs(), cfg.limit_tokens, ("wikitext",))
            case "pg19":
                pg19_stream(sc, cfg)
            case "blimp":
                conts = blimp_data(sc, cfg)[1]
                sc.shared_plan([[sc.eot]] * len(conts), conts, ("blimp_encoded", sc.ident, cfg.limit))
            case "lambada":
                _, ctxs, conts = lambada_data(sc, cfg)
                sc.shared_plan(ctxs, conts, ("lambada_encoded", sc.ident))
            case "arc_easy" | "arc_challenge" | "mmlu" | "lama" | "story_cloze" | "hellaswag" | "piqa" | "sciq" | "copa" | "winogrande" | "cbt_cn" | "cbt_ne":
                ctxs, conts, *_ = cached(("mc_encoded", task, sc.ident, cfg.limit), lambda: mc_encoded(sc, task, cfg.limit))
                sc.shared_plan(ctxs, conts, ("mc_encoded", task, sc.ident, cfg.limit))
    except Exception:
        pass


def run_task(sc: Scorer, task: str, cfg: EvalConfig) -> dict:
    match task:
        case "val":
            return task_val_hf(sc, cfg) if isinstance(sc, HFScorer) else task_val(sc, cfg)
        case "wikitext":
            return task_wikitext(sc, cfg)
        case "pg19":
            return task_pg19(sc, cfg)
        case "blimp":
            return task_blimp(sc, cfg)
        case "lambada":
            return task_lambada(sc, cfg)
        case "synth_kv" | "synth_copy" | "synth_fact":
            return task_synth_mc(sc, task, cfg)
        case "synth_lambada":
            return task_synth_lambada(sc, cfg)
        case "synth_repetition":
            return task_synth_repetition(sc, cfg)
        case "synth_loop":
            return task_synth_loop(sc, cfg)
        case _:
            return task_mc(sc, task, cfg)


def flatten(prefix: str, value, out: dict[str, float]) -> dict[str, float]:
    """<prefix>/<task>/<metric>/... for the numbers of a nested result (the 67 blimp paradigms and 57 mmlu subjects stay in eval.json)."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k not in ("paradigms", "subjects"):
                flatten(f"{prefix}/{k}", v, out)
    elif isinstance(value, (int, float)):
        out[prefix] = float(value)
    return out


def summary_line(task: str, r: dict) -> str:
    parts = []
    for key, fmt in (("bpb", "{:.4f}"), ("loss", "{:.4f}"), ("word_ppl", "{:.1f}"), ("ppl", "{:.1f}")):
        if key in r:
            parts.append(f"{key} {fmt.format(r[key])}")
    for key in ("acc", "acc_norm"):
        if key in r:
            parts.append(f"{key} {r[key]:.4f}" + (f" ± {r[key + '_se']:.4f}" if key + "_se" in r else ""))
    for key in ("gain_bits", "base_bits", "copy_bits", "rep4", "distinct2", "looped"):
        if key in r:
            parts.append(f"{key} {r[key]:.4f}" + (f" ± {r[key + '_se']:.4f}" if key + "_se" in r else ""))
    if r.get("harness"):
        parts.append(f"(n {r['n']:,}, {r['harness']})" if "n" in r else f"({r['harness']})")
    elif "chance" in r:
        parts.append(f"(chance {r['chance']:.2f}, n {r['n']:,}" + (f", {r['skipped']} too long for the window" if r.get("skipped") else "") + ")")
    elif "tokens" in r:
        parts.append(f"({r['tokens']:,} tokens)")
    elif "n" in r and task.startswith("synth"):
        parts.append(f"(n {r['n']:,}" + (f", {r['skipped']} too long for the window" if r.get("skipped") else "") + ")")
    return f"  {task:<18}" + "  ".join(parts)


def resolve_ckpt(path: Path) -> Path:
    return path / "checkpoints" / "last.ckpt" if path.is_dir() else path


def eval_identity(path: Path, cfg: EvalConfig) -> tuple[str, dict]:
    with path.open("rb") as f:
        checkpoint = hashlib.file_digest(f, "sha256").hexdigest()
    settings = {
        "limit": cfg.limit,
        "limit_tokens": cfg.limit_tokens,
        "pg19_chars": cfg.pg19_chars,
        "batch_tokens": cfg.batch_tokens,
    }
    if not cfg.exact:
        settings["classifier"] = "bf16"  # the numerics of `Scorer.fast`; --exact keeps the settings (and so the keys) of the float32 evaluations before it
        if cfg.bf16_residual:
            settings["residual"] = "bf16"  # a different numeric path: its own key, and the keys without the flag are unchanged
    if cfg.harness == "official":
        from evaluation.harness import official_version

        settings["harness"] = official_version()  # the harness release is part of the key: another version scores another way
        settings["official_bos"] = cfg.official_bos
    key = hashlib.sha256(json.dumps([checkpoint, settings], sort_keys=True).encode()).hexdigest()
    return key, {"checkpoint_sha256": checkpoint, "settings": settings}


def save_task(run_dir: Path, key: str, info: dict, task: str, result: dict, *, latest: bool, latest_file: str = "eval.json") -> None:
    directory = run_dir / "eval"
    directory.mkdir(exist_ok=True)
    out = directory / f"{key}.json"
    with FileLock(str(directory / ".lock")):
        report = json.loads(out.read_text()) if out.exists() else {**info, "tasks": {}}
        report["tasks"][task] = result
        write_json(out, report)
        if latest:
            write_json(run_dir / latest_file, report)


def log_hf_wandb(run_dir: Path, info: dict, results: dict) -> None:
    """One W&B run per Hugging Face model, in the group "hf-reference", holding only the evaluation numbers (eval/<task>/<metric>,
    the names of our own runs' evaluations) and a config naming the model: a reference line to chart our runs against.
    A failure here loses nothing: the results are already saved."""
    try:
        import wandb

        config = {k: info[k] for k in ("model", "revision", "n_params", "dataset") if k in info} | {"block": info["settings"]["block"]}
        run = wandb.init(
            project=PROJECT, group="hf-reference", name=info["model"], job_type="eval", config=config, dir=str(run_dir), settings=wandb.Settings(silent=True)
        )
        values = flatten("eval", results, {})
        run.log(values)
        run.finish()
        print(f"  logged {len(values)} values to W&B run {run.id} (group hf-reference)")
    except Exception as e:
        print(f"  W&B logging failed ({type(e).__name__}: {e}); the numbers are saved locally")


HF_SKIP = ("synth_copy", "synth_loop")  # token ids of our tokenizer: not what a Hugging Face model reads


def hf_tasks(cfg: EvalConfig, corpus: Path) -> tuple[str, ...]:
    """The tasks of an `--hf` run: the suite without the sets of our token ids, and without the synthetic sets when they are not built (as `eval`)."""
    if bad := [t for t in cfg.tasks if t in HF_SKIP]:
        raise SystemExit(f"{', '.join(bad)} hold our tokenizer's token ids: leave them out for a Hugging Face model")
    if cfg.tasks:
        return cfg.tasks
    tasks = [t for t in ALL_TASKS if t not in HF_SKIP]
    if not ((cfg.synth or corpus / "synthetic") / "manifest.json").is_file():
        print("no synthetic sets for this corpus (`cli.py synth` builds them): skipping the synth_* tasks")
        tasks = [t for t in tasks if not t.startswith("synth")]
    return tuple(tasks)


def run_hf(cfg: EvalConfig) -> None:
    """Scores Hugging Face models (`--hf`) on the suite, as a reference for our own models: <runs>/gpt/hf/<model>/eval/."""
    from huggingface_hub import model_info
    from zoo.paths import runs_root

    for model_id in cfg.hf:
        sc = HFScorer(model_id, cfg.batch_tokens, cfg.hf_block, tokens_dir(cfg.hf_tokenizer, cfg.hf_vocab, cfg.hf_source))
        revision = model_info(model_id).sha
        settings = {"limit": cfg.limit, "limit_tokens": cfg.limit_tokens, "pg19_chars": cfg.pg19_chars, "batch_tokens": cfg.batch_tokens, "block": sc.bs}
        key = hashlib.sha256(json.dumps([model_id, revision, settings], sort_keys=True).encode()).hexdigest()
        run_dir = runs_root("gpt") / "hf" / model_id.replace("/", "__")
        run_dir.mkdir(parents=True, exist_ok=True)
        info = {"model": model_id, "revision": revision, "settings": settings, "n_params": sc.n_params, "dataset": sc.dataset}
        tasks = hf_tasks(cfg, sc.corpus)
        print(f"{model_id}: {sc.n_params / 1e6:.1f}M parameters, window {sc.bs}, eos id {sc.eot}; tasks {', '.join(tasks)}")
        latest = not cfg.limit and not cfg.limit_tokens and cfg.pg19_chars == EvalConfig.pg19_chars
        results = {}
        for task in tasks:
            result = run_task(sc, task, cfg)
            save_task(run_dir, key, info, task, result, latest=latest)
            results[task] = result
            print(summary_line(task, result), flush=True)
        print(f"  wrote {run_dir / 'eval' / (key + '.json')}")
        if cfg.wandb and latest:
            log_hf_wandb(run_dir, info, results)
        del sc
        torch.cuda.empty_cache()


def checkpoint_identities(cfg: EvalConfig):
    """For each checkpoint in turn: its resolved path, its `stat` from before it was read, and its results key and provenance. The next one is hashed on a thread while the
    caller scores the current (`hashlib` releases the GIL), so only the first hash is waited for. A missing file raises when its turn comes, as it did in the plain loop."""

    def identify(raw):
        path = resolve_ckpt(raw).resolve(strict=True)
        before = path.stat()  # the caller compares it with the stat after loading: the file must not change from before the hash to after the load
        return (path, before, *eval_identity(path, cfg))

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(identify, cfg.ckpts[0]) if cfg.ckpts else None
        for i in range(len(cfg.ckpts)):
            current = pending
            pending = pool.submit(identify, cfg.ckpts[i + 1]) if i + 1 < len(cfg.ckpts) else None
            yield current.result()


def run_eval(cfg: EvalConfig) -> None:
    if cfg.hf:
        return run_hf(cfg)
    if not cfg.ckpts:
        raise SystemExit("give at least one run directory or checkpoint: `eval runs/gpt/<run id>`, or Hugging Face models with --hf")
    official = cfg.harness == "official"
    if official:
        from evaluation.harness import OFFICIAL, official_version, run_official

        official_version()  # fails here, not after the first checkpoint is loaded, when lm-evaluation-harness is not installed
    device = get_device()
    latest = not cfg.limit and not cfg.limit_tokens and cfg.pg19_chars == EvalConfig.pg19_chars
    latest_file, wandb_prefix = ("eval_official.json", "eval_official") if official else ("eval.json", "eval")
    for path, before, key, provenance in checkpoint_identities(cfg):
        module = load_scoring_model(path, device)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise RuntimeError(f"{path} changed while loading; evaluate a stable checkpoint")
        mc = module.cfg
        tasks = cfg.tasks or ALL_TASKS
        if not cfg.tasks and not ((cfg.synth or corpus_root(mc) / "synthetic") / "manifest.json").is_file():
            print("no synthetic sets for this corpus (`cli.py synth` builds them): skipping the synth_* tasks")
            tasks = [t for t in tasks if not t.startswith("synth")]
        run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        print(f"{run_dir.name}: {mc.n_layers} layers x {mc.dim}, {mc.n_params / 1e6:.2f}M parameters ({mc.n_params_body / 1e6:.2f}M outside the embedding), {module.tokens_seen:,} tokens, {mc.tokenizer}-{mc.vocab_size} on {mc.mix}; tasks {', '.join(tasks)}")
        sc = Scorer(module, cfg.batch_tokens)
        sc.fast = sc.fast and not cfg.exact
        if cfg.bf16_residual and sc.fast:  # the embedding's bf16 output starts the stream in bf16, as the fused norms and sublayers already work in it
            next(m for m in sc.net.modules() if isinstance(m, torch.nn.Embedding)).register_forward_hook(lambda m, i, o: o.to(torch.bfloat16))
        if cfg.compile:
            sc.enable_compile()
        info = {
            **provenance, "ckpt": str(path), "tokenizer": mc.tokenizer, "vocab_size": mc.vocab_size, "mix": mc.mix, "n_params": mc.n_params,
            "n_params_body": mc.n_params_body, "tokens_seen": module.tokens_seen,
            "flops": module.tokens_seen * mc.train_flops_per_token,
        }
        results = {}
        saved_file = run_dir / "eval" / f"{key}.json"
        saved = json.loads(saved_file.read_text()).get("tasks", {}) if cfg.skip_saved and saved_file.exists() else {}
        covered = [t for t in tasks if official and t in OFFICIAL and t not in saved]  # scored by the harness, in one call; the others by us
        todo = [t for t in tasks if t not in saved and t not in covered]
        with ThreadPoolExecutor(1) as prefetch:  # the encodings of the later tasks are built on the CPU while the GPU scores the first
            for task in todo[1:]:
                prefetch.submit(prepare_task, sc, task, cfg)
            try:
                official_results = run_official(sc, covered, cfg.limit, cfg.official_bos) if covered else {}
                for task in tasks:
                    if task in saved:
                        result = saved[task]
                    else:
                        result = official_results[task] if task in official_results else run_task(sc, task, cfg)
                        if official and task not in official_results:
                            result = {**result, "harness": "ours"}  # no official version of this task: marked, so a report says where each number came from
                        save_task(run_dir, key, info, task, result, latest=latest, latest_file=latest_file)
                    results[task] = result
                    print(summary_line(task, result), flush=True)
            finally:
                prefetch.shutdown(wait=False, cancel_futures=True)
                if any(t not in saved for t in results):
                    print(f"  wrote {run_dir / 'eval' / (key + '.json')}")
                if results:
                    if cfg.wandb and latest:  # the same names in every run, so W&B can tabulate and plot them; a quick check (--limit ...) must not replace a full one
                        log_wandb(run_dir, flatten(wandb_prefix, results, {}), module.tokens_seen // mc.global_batch)
        del module, sc
        torch.cuda.empty_cache()


def wandb_run_id(run_dir: Path) -> str:
    """The W&B id of a run: the one in its `wandb/run-<time>-<id>` folder. A sweep agent chooses the id itself, so it is not always the run directory's name."""
    folders = sorted((run_dir / "wandb").glob("run-*-*"))
    return folders[-1].name.rsplit("-", 1)[1] if folders else run_dir.name


def log_wandb(run_dir: Path, values: dict[str, float], step: int) -> None:
    """Logs the numbers to the run's W&B run as one more history row, at the run's last `trainer/global_step` (which also
    puts them in the summary). A summary alone gives a table column but no point for a chart, whose panels plot history.
    A failure here loses nothing: eval.json is already written."""
    try:
        import wandb

        run_id = wandb_run_id(run_dir)
        run = wandb.init(project=PROJECT, id=run_id, resume="allow", dir=str(run_dir), settings=wandb.Settings(silent=True))
        run.log({**values, "trainer/global_step": step})
        run.finish()
        print(f"  logged {len(values)} values to W&B run {run_id}")
    except Exception as e:
        print(f"  W&B logging failed ({type(e).__name__}: {e}); the numbers are saved locally")
