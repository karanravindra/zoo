"""GPT: a Llama-style language model, pretrained on a token corpus.

  uv run projects/gpt/cli.py download --source <name>          raw text of one source (fineweb-edu, wiki, code, math, books, chat), enough for 500M tokens at vocab 4096
  uv run projects/gpt/cli.py tokenizer [--name base]           one BPE of 32,768 on a byte-balanced sample of the sources, and its 4,096 ... 24,576 prefixes
  uv run projects/gpt/cli.py encode [--tokenizer base]         encode the sources with every size of a tokenizer set into token shards
  uv run projects/gpt/cli.py pretrain [flags]                  pretrain on a mix of the encoded sources (--tokenizer, --vocab-size, --mix a=0.6,b=0.4)
  uv run projects/gpt/cli.py prepare-sft [--mix ...]           prepare reproducible SFT splits
  uv run projects/gpt/cli.py sft --base-ckpt <checkpoint>       train on assistant turns
  uv run projects/gpt/cli.py reader-sft [flags]                train the reader-v1 preset
  uv run projects/gpt/cli.py reader-eval <checkpoint>...       evaluate reader checkpoints
  uv run projects/gpt/cli.py grpo --sft-ckpt <checkpoint>     optimize a selected reader checkpoint
  uv run projects/gpt/cli.py chat --ckpt <checkpoint>          chat in the terminal
  uv run projects/gpt/cli.py chat-eval <checkpoint>...         score the fixed instruction suite
  uv run projects/gpt/cli.py describe [model flags]            print torch's environment and a model's summary: no corpus, no training
  uv run projects/gpt/cli.py sample --ckpt <checkpoint> [flags]  continue a prompt
  uv run projects/gpt/cli.py prepare-evals [--source ...]      download the evaluation sets, save the validation documents' metadata
  uv run projects/gpt/cli.py eval <run dir or checkpoint>...   score checkpoints: loss sets, grammar, zero-shot multiple choice; writes eval.json
  uv run projects/gpt/cli.py baseline --synth DIR [--model gpt2] [--limit N]  score a GPT-2-style Hugging Face causal LM (GPT-2 by default) on the text tasks, for comparison
  uv run projects/gpt/cli.py synth [--n 500] [--out DIR]       build the synthetic evaluation sets from a source's validation split, print a few items of each
  uv run --group gpt projects/gpt/cli.py workspace [--views ...]  build (or rebuild in place) the W&B saved views: training, evals, lr, tokens, moe
  uv run projects/gpt/cli.py diagnostic --ckpt <checkpoint>    offline development diagnostics of one checkpoint
  uv run projects/gpt/cli.py import-sources --manifest FILE    import audited local JSONL sources as raw corpora
  uv run projects/gpt/cli.py context-documents --output FILE   write the small synthetic prose pilot as JSONL
  uv run projects/gpt/cli.py corpus-build --spec FILE --out FILE             freeze the identity of an encoded corpus
  uv run projects/gpt/cli.py corpus-verify --manifest FILE --spec FILE --mix ...  check a corpus and its one-pass capacity
  uv run projects/gpt/cli.py backfill-pretrain --run-ids ID... [--apply]     fill in the config.json of old pretrain runs
  uv run --group gpt projects/gpt/cli.py profile [--run]       time synthetic training steps (JSON on stdout, no W&B)
  uv run --group gpt projects/gpt/cli.py benchmark [--run]     a sweep of `profile` over batch sizes (JSONL report, no W&B)
  uv run projects/gpt/cli.py swa-perf --run-id ID              sliding-window attention study timings (perf.json, no W&B)
  uv run --group gpt projects/gpt/cli.py figures               redraw the figures of notes/scaling-study.md

`<command> --help` lists a command's flags. SFT takes the base stage's checkpoint (`--base-ckpt`).
A run is a W&B run in the `gpt` project (group `pretrain`, `sft`, or `grpo`),
with local files in `<runs>/gpt/<run id>/`: `checkpoints/` (the best by val/loss, plus last.ckpt), `config.json`,
`csv/metrics.csv`.
"""

import hashlib
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import tyro
from bench.benchmark_training import Sweep
from bench.options import ProfileConfig
from bench.swa_perf import Args as SWAPerfConfig
from config import (
    ARCH_FIELDS, BaselineConfig, ChatConfig, ChatEvalConfig, Config, DescribeConfig, DiagnosticConfig, DownloadConfig, EncodeConfig, EvalConfig, GRPOConfig, PrepareEvalsConfig,
    PrepareSFTConfig, ReaderEvalConfig, ReaderSFTConfig, SampleConfig, SFTConfig, SynthConfig, TokenizerConfig, WorkspaceConfig, flops_note,
)
from data import consumed, corpus_root, load_meta, load_tokenizer, tokens_dir
from model import Llama
from notes.options import Figures
from prep.backfill_pretrain import Command as BackfillPretrainConfig
from prep.context_documents import Config as ContextDocumentsConfig
from prep.corpus_manifest import Build as CorpusBuildConfig
from prep.corpus_manifest import Verify as CorpusVerifyConfig
from prep.prepare import ImportSources

from zoo.data.text import Shards
from zoo.utils.device import get_device, seed_everything

PROJECT = "gpt"


RESUME_MUST_MATCH = (
    *(f for f in ARCH_FIELDS if f != "eot_id"),  # the model (`config.VARIANTS`); the end-of-text id comes with the corpus
    *"aspect moe_aux fp8 tokenizer mix global_batch lr lr_width_exp weight_decay beta2 optimizer muon_lr muon_momentum lr_schedule warmup grad_clip ema fast_ema seed midtrain corpus_manifest corpus_sha256".split(),
)  # what a resumed run must share with its checkpoint: the model, the optimizer and the data order (the mix, so the same windows in the same plan)


def resume_mismatches(old: dict, cfg: Config) -> list[str]:
    """The `RESUME_MUST_MATCH` flags whose value differs from the checkpoint's config `old`. A flag the checkpoint predates
    counts as its default, so a checkpoint made before `--moe-experts` existed is a dense model."""
    default = lambda f: Config.__dataclass_fields__[f].default
    return [f"--{f.replace('_', '-')}: checkpoint {old.get(f, default(f))!r}, now {getattr(cfg, f)!r}" for f in RESUME_MUST_MATCH if old.get(f, default(f)) != getattr(cfg, f)]


def mix_window_count(lengths: dict[str, int], weights: dict[str, float]) -> int:
    """Number of windows in data.mix_plan, including per-source rounding."""
    n = int(min(lengths[name] / weight for name, weight in weights.items()))
    return sum(int(n * weight) for weight in weights.values())


def resume_state(cfg: Config, n_windows: int) -> tuple[dict, list[dict]]:
    """Validates `--resume` against the checkpoint and returns it with the data order stages of the run it continues."""
    ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
    old = ckpt["hyper_parameters"]["cfg"]
    bad = resume_mismatches(old, cfg)
    if bad:
        raise SystemExit("--resume: these differ from the checkpoint's run (pass the same values):\n  " + "\n  ".join(bad))
    if cfg.lr_schedule != "constant":
        raise SystemExit(f"--resume needs a constant learning rate: a {cfg.lr_schedule!r} schedule depends on the total number of steps, which a longer run changes")
    order = ckpt.get("data_order")
    if order is None:
        if not cfg.allow_repeat_data:
            raise SystemExit(f"--resume: {cfg.resume} does not record its data order (it was made before resume support), so the windows it saw are unknown and the continuation would repeat some of them. "
                             "Pass --allow-repeat-data to continue anyway on a fresh permutation, or restart from scratch.")
        seen = ckpt["tokens_seen"] // cfg.block_size
        print(f"WARNING: unknown data order; roughly {seen:,} windows were seen and a fresh permutation will repeat about that share of them.")
        return ckpt, []
    assert order["seed"] == cfg.seed and order["block_size"] == cfg.block_size, order
    if any(st["n"] != n_windows for st in order["stages"]):
        raise SystemExit(f"--resume: the checkpoint's data order is over {order['stages'][0]['n']:,} windows, the mix now has {n_windows:,}: the sources were encoded again or the mix changed")
    return ckpt, order["stages"]


def pretrain(cfg: Config) -> None:
    from datamodule import GPTData
    from pretrain import LitGPT, ValSchedule
    from torchinfo import summary

    from zoo.training import make_trainer

    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    weights = cfg.mix_weights
    if cfg.corpus_manifest:
        digest = hashlib.sha256(Path(cfg.corpus_manifest).read_bytes()).hexdigest()
        if cfg.corpus_sha256 and cfg.corpus_sha256 != digest:
            raise ValueError("corpus_sha256 does not match the manifest")
        cfg.corpus_sha256 = digest
    train_meta = {name: load_meta(corpus_root(cfg, name), "train") for name in weights}
    val_meta = {name: load_meta(corpus_root(cfg, name), "validation") for name in cfg.val_names}
    for name, meta in {**train_meta, **val_meta}.items():
        if meta["vocab_size"] != cfg.vocab_size:
            raise SystemExit(f"{corpus_root(cfg, name)} has vocab {meta['vocab_size']}, --vocab-size is {cfg.vocab_size}")
    # The corpus decides the end-of-text id and the bytes per token, so the config that is logged and saved in checkpoints is the one that ran.
    cfg.eot_id = next(iter(train_meta.values()))["eot_id"]
    cfg.tokens_per_byte = {name: meta["length"] / meta["num_bytes"] for name, meta in val_meta.items()}
    lengths = {name: (meta["length"] - 1) // cfg.block_size for name, meta in train_meta.items()}
    n_windows = mix_window_count(lengths, weights)
    train_tokens = n_windows * cfg.block_size + 1
    ckpt, stages = resume_state(cfg, n_windows) if cfg.resume else (None, [])
    seen = consumed(stages)
    if cfg.max_flops or cfg.tokens_per_param:  # needs the vocabulary above: the output projection is part of the parameters and the FLOPs per token
        wanted = cfg.budget_wanted
        cfg.max_steps = cfg.budget_steps(train_tokens)
        if wanted > cfg.max_steps + cfg.val_every:
            print(f"WARNING: {f'max_flops {cfg.max_flops:.1e}' if cfg.max_flops else f'tokens_per_param {cfg.tokens_per_param:g}'} needs {wanted:,} steps but one pass over the {train_tokens:,}-token mix is {cfg.max_steps:,}: capped, because more would repeat data (download more text, or mix in fewer sources, for a longer run)")
    if cfg.corpus_manifest:
        from prep.corpus_manifest import verify_corpus

        roots = {name: corpus_root(cfg, name) for name in set(weights) | set(cfg.val_names)}
        verify_corpus(cfg, roots, parent_ckpt=Path(cfg.midtrain) if cfg.midtrain else None)
    if cfg.corpus_manifest and cfg.max_steps * cfg.global_batch > n_windows * cfg.block_size:
        raise ValueError("training budget exceeds the usable whole windows in the verified corpus")
    if ckpt is not None:
        done = ckpt["global_step"]
        if cfg.max_steps <= done:
            raise SystemExit(f"--resume: the checkpoint is at step {done:,} and the budget is {cfg.max_steps:,} steps in total: raise --max-flops or --tokens-per-param (they are the run's total, not the extra)")
        print(f"Resuming {cfg.resume} at step {done:,} ({ckpt['tokens_seen']:,} tokens): {cfg.max_steps - done:,} more steps on {n_windows - len(seen):,} unseen windows")
    if cfg.cooldown:
        start = cfg.max_steps - cfg.cooldown
        if cfg.lr_schedule != "constant" or start < cfg.warmup:
            raise SystemExit(f"--cooldown needs --lr-schedule constant and at most max_steps - warmup = {cfg.max_steps - cfg.warmup:,} steps (it is {cfg.cooldown:,})")
        if ckpt is not None and start != ckpt["global_step"]:
            raise SystemExit(f"--cooldown: the decay starts at step {start:,} (max_steps {cfg.max_steps:,} - cooldown {cfg.cooldown:,}) but the checkpoint is at step {ckpt['global_step']:,}: "
                             "a gap would run on at the peak LR, an overlap would jump the LR down at the resume. Set --max-flops so that the two match")
        print(f"LR: the peak until step {start:,}, then a linear decay to {cfg.min_lr_ratio:g} x peak over the last {cfg.cooldown:,} steps")
    tokens = cfg.max_steps * cfg.global_batch
    print(f"{cfg.tokenizer}-{cfg.vocab_size}, mix {', '.join(f'{k} {v:.2f}' for k, v in weights.items())}: {train_tokens:,} train tokens per epoch; validated on {', '.join(cfg.val_names)}; {cfg.n_layers} layers x {cfg.dim} wide, {cfg.n_params / 1e6:.2f}M parameters ({cfg.n_params_body / 1e6:.2f}M outside the embedding), peak lr {cfg.peak_lr:.2e}")
    if cfg.moe_experts:
        print(f"MoE: {len(cfg.moe_layers)} layers of {cfg.moe_shared} shared + {cfg.moe_experts} routed experts (top {cfg.moe_top_k}, hidden {cfg.moe_hidden} each); {cfg.n_params_active / 1e6:.2f}M parameters active per token, balance loss {cfg.moe_aux:g}")
    print(f"{cfg.global_batch:,} tokens per step ({cfg.grad_accum} micro-batches of {cfg.batch_size} x {cfg.block_size}); {cfg.max_steps:,} steps = {tokens:,} tokens = {tokens / cfg.n_params_active:.1f} per parameter = {tokens * cfg.train_flops_per_token:.2e} FLOPs")
    if note := flops_note(cfg):
        print(note)
    val_steps = [s for s in cfg.val_steps if ckpt is None or s > ckpt["global_step"]]
    print(f"{len(val_steps)} validations: every {cfg.val_every} steps at first, then {cfg.val_growth:.0%} further apart each time" + (f", the last at step {val_steps[-1]:,}" if val_steps else ""))
    del ckpt  # Lightning loads it again for fit; do not retain a second optimizer/model copy in RAM
    module = LitGPT(asdict(cfg))
    if cfg.midtrain and not cfg.resume:
        from pretrain import init_midtrain

        init_midtrain(module, Path(cfg.midtrain))
    module.prev_stages, module.n_windows = stages, n_windows
    summary(module.net, input_data=torch.zeros(1, cfg.block_size, dtype=torch.long), device="cpu", depth=2)

    trainer = make_trainer(
        cfg, PROJECT, stage="pretrain", monitor="val/loss", mode="min", callbacks=[ValSchedule(val_steps)],
        val_check_interval=cfg.grad_accum, check_val_every_n_epoch=None,  # asked after every optimizer step (in micro-batches, across epochs); ValSchedule says when to
        accumulate_grad_batches=cfg.grad_accum,
        devices=cfg.devices, strategy="ddp" if cfg.devices > 1 else "auto",
    )  # fmt: skip
    trainer.fit(module, GPTData(cfg, seen=seen), ckpt_path=cfg.resume or None)
    # The corpus has no test split: the validation windows chose the checkpoint and are the final score.


def sample(cfg: SampleConfig) -> None:
    from pretrain import LitGPT

    from zoo.training import load_module

    seed_everything(cfg.seed)
    device = get_device()
    module = load_module(LitGPT, cfg.ckpt, map_location=device).to(device)
    model_cfg = module.cfg
    tok = load_tokenizer(model_cfg)
    ids = [int(t) for t in tok.encode(cfg.prompt)] if cfg.prompt else [model_cfg.eot_id]
    prompt = torch.tensor([ids] * cfg.num_samples, device=device)
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        out = module.net.generate(prompt, cfg.max_tokens, cfg.temperature, cfg.top_k, eos_id=model_cfg.eot_id, generator=g, repetition_penalty=cfg.repetition_penalty)
    for i, row in enumerate(out.tolist()):
        n = len(ids)
        if model_cfg.eot_id in row[n:]:  # drop everything from the first generated end-of-text on
            row = row[: n + row[n:].index(model_cfg.eot_id)]
        print(f"--- sample {i} ---\n{tok.decode(row).decode('utf-8', errors='replace')}\n")


def synth(cfg: SynthConfig) -> None:
    from evaluation import synth as syn

    root = tokens_dir(cfg.tokenizer, cfg.vocab_size, cfg.source)
    tok = load_tokenizer(Config(tokenizer=cfg.tokenizer, vocab_size=cfg.vocab_size, mix=cfg.source))
    val_meta, train_meta = load_meta(root, "validation"), load_meta(root, "train")
    val = Shards(root / "validation", meta=val_meta)
    train = Shards(root / "train", meta=train_meta)
    val_ids = np.asarray(val[0 : len(val)], dtype=np.int64)
    train_ids = np.asarray(train[0 : min(len(train), syn.LM_TOKENS)], dtype=np.int64)
    docs = syn.documents(val_ids, val_meta["eot_id"], tok)
    sets, manifest = syn.build(docs=docs, val_ids=val_ids, train_ids=train_ids, tok=tok, meta=val_meta, n=cfg.n, seed=cfg.seed,
                               block_size=cfg.block_size, dataset=f"{cfg.tokenizer}-{cfg.vocab_size}/{cfg.source}", tokenizer=root / "tokenizer.json")
    for name, items in sets.items():
        syn.show(name, items, cfg.show)
    out = cfg.out or root / "synthetic"
    syn.write(out, sets, manifest)
    print(f"\nwrote {len(sets)} sets and manifest.json to {out}")


def describe(cfg: DescribeConfig) -> None:
    from torchinfo import summary

    """The torch environment, the model of the flags (the same network as `pretrain`), its torchinfo summary and one forward pass on CPU."""
    print("== torch")
    print(f"  version {torch.__version__}, cuda build {torch.version.cuda}, cuda available {torch.cuda.is_available()}, mps available {torch.backends.mps.is_available()}")
    print(f"  selected device {get_device()}, default dtype {torch.get_default_dtype()}, threads {torch.get_num_threads()}")
    print("== model")
    print(f"  {cfg.n_layers} layers x {cfg.dim} wide, {cfg.n_heads} heads x {cfg.head_dim}, MLP hidden {cfg.hidden_dim}, block_size {cfg.block_size}, vocab {cfg.vocab_size}, tied {cfg.tie_embeddings}, input_proj {cfg.input_proj}")
    if cfg.moe_experts:
        print(f"  MoE layers {sorted(i + 1 for i in cfg.moe_layers)}: {cfg.moe_shared} shared + {cfg.moe_experts} routed experts of hidden size {cfg.moe_hidden} (top {cfg.moe_top_k}), {cfg.moe_impl} dispatch; the other layers are dense")
        print(f"  {cfg.n_params_active / 1e6:.2f}M of the parameters are active per token")
    print(f"  {cfg.n_params / 1e6:.2f}M parameters ({cfg.n_params_body / 1e6:.2f}M outside the embedding), {cfg.train_flops_per_token:.3e} training FLOPs per token")
    if note := flops_note(cfg):
        print(f"  {note}")
    summary(Llama(cfg).eval(), input_data=torch.zeros(1, cfg.block_size, dtype=torch.long), device="cpu", depth=3)


Command = (
    Annotated[DownloadConfig, tyro.conf.subcommand("download")]
    | Annotated[TokenizerConfig, tyro.conf.subcommand("tokenizer")]
    | Annotated[EncodeConfig, tyro.conf.subcommand("encode")]
    | Annotated[Config, tyro.conf.subcommand("pretrain")]
    | Annotated[PrepareSFTConfig, tyro.conf.subcommand("prepare-sft")]
    | Annotated[SFTConfig, tyro.conf.subcommand("sft")]
    | Annotated[ReaderSFTConfig, tyro.conf.subcommand("reader-sft")]
    | Annotated[ReaderEvalConfig, tyro.conf.subcommand("reader-eval")]
    | Annotated[GRPOConfig, tyro.conf.subcommand("grpo")]
    | Annotated[ChatConfig, tyro.conf.subcommand("chat")]
    | Annotated[ChatEvalConfig, tyro.conf.subcommand("chat-eval")]
    | Annotated[DiagnosticConfig, tyro.conf.subcommand("diagnostic")]
    | Annotated[DescribeConfig, tyro.conf.subcommand("describe")]
    | Annotated[SampleConfig, tyro.conf.subcommand("sample")]
    | Annotated[PrepareEvalsConfig, tyro.conf.subcommand("prepare-evals")]
    | Annotated[EvalConfig, tyro.conf.subcommand("eval")]
    | Annotated[SynthConfig, tyro.conf.subcommand("synth")]
    | Annotated[BaselineConfig, tyro.conf.subcommand("baseline")]
    | Annotated[WorkspaceConfig, tyro.conf.subcommand("workspace")]
    | Annotated[ImportSources, tyro.conf.subcommand("import-sources")]
    | Annotated[ContextDocumentsConfig, tyro.conf.subcommand("context-documents")]
    | Annotated[CorpusBuildConfig, tyro.conf.subcommand("corpus-build")]
    | Annotated[CorpusVerifyConfig, tyro.conf.subcommand("corpus-verify")]
    | Annotated[BackfillPretrainConfig, tyro.conf.subcommand("backfill-pretrain")]
    | Annotated[ProfileConfig, tyro.conf.subcommand("profile")]
    | Annotated[Sweep, tyro.conf.subcommand("benchmark")]
    | Annotated[SWAPerfConfig, tyro.conf.subcommand("swa-perf")]
    | Annotated[Figures, tyro.conf.subcommand("figures")]
)


def main(cmd: Command) -> None:
    match cmd:
        case DownloadConfig():
            from prep.prepare import download_source

            download_source(cmd)
            sys.stdout.flush()
            os._exit(0)  # the stream is abandoned half read, and pyarrow's prefetch threads crash the interpreter's normal shutdown (exit code 134) after the files are written
        case TokenizerConfig():
            from prep.prepare import train_tokenizers

            train_tokenizers(cmd)
        case EncodeConfig():
            from prep.prepare import encode_source

            encode_source(cmd)
        case DescribeConfig():  # before Config: a subclass
            describe(cmd)
        case Config():
            pretrain(cmd)
        case PrepareSFTConfig():
            from posttrain.sft_data import prepare_sft

            prepare_sft(cmd)
        case SFTConfig():
            from posttrain.sft import train_sft

            train_sft(cmd)
        case ReaderEvalConfig():
            from posttrain.reader_eval import run_reader_eval

            run_reader_eval(cmd)
        case GRPOConfig():
            from posttrain.grpo import train_grpo

            train_grpo(cmd)
        case ChatConfig():
            from posttrain.chat import run_chat

            run_chat(cmd)
        case ChatEvalConfig():
            from posttrain.chat_eval import run_chat_eval

            run_chat_eval(cmd)
        case DiagnosticConfig():
            from evaluation.diagnostics import run_diagnostics

            run_diagnostics(cmd)
        case SampleConfig():
            sample(cmd)
        case SynthConfig():
            synth(cmd)
        case BaselineConfig():
            from evaluation.baseline import run_baseline

            run_baseline(cmd)
        case PrepareEvalsConfig():
            from evaluation.evals import prepare_evals

            prepare_evals(cmd)
        case EvalConfig():
            from evaluation.evals import run_eval

            run_eval(cmd)
        case WorkspaceConfig():
            from tools.workspace import run_workspace

            run_workspace(cmd)
        case ImportSources():
            from prep.prepare import import_sources

            import_sources(cmd)
        case ContextDocumentsConfig():
            from prep.context_documents import main as write_context_documents

            write_context_documents(cmd)
        case CorpusBuildConfig() | CorpusVerifyConfig():
            from prep.corpus_manifest import main as corpus_manifest

            corpus_manifest(cmd)
        case BackfillPretrainConfig():
            from prep.backfill_pretrain import backfill

            backfill(cmd.root, cmd.run_ids, cmd.apply)
        case ProfileConfig():
            from bench.profile_training import main as profile

            profile(cmd)
        case Sweep():
            from bench.benchmark_training import main as benchmark

            benchmark(cmd)
        case SWAPerfConfig():
            from bench.swa_perf import main as swa_perf

            swa_perf(cmd)
        case Figures():
            from notes.figures import main as figures

            figures(cmd)


if __name__ == "__main__":
    main(tyro.cli(Command, description=__doc__))
