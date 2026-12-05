"""GPT: a Llama-style language model, pretrained on a token corpus.

  uv run projects/gpt/cli.py prepare [--dataset fineweb-edu]   download, train the tokenizer, write token shards
  uv run projects/gpt/cli.py mix [flags]                       a prepared corpus plus English Wikipedia (WikiText-103's validation and test articles left out)
  uv run projects/gpt/cli.py pretrain [flags]                  pretrain on the prepared corpus
  uv run projects/gpt/cli.py describe [model flags]            print torch's environment and a model's summary: no corpus, no training
  uv run projects/gpt/cli.py sample --ckpt <checkpoint> [flags]  continue a prompt
  uv run projects/gpt/cli.py prepare-evals [--dataset ...]     download the evaluation sets, save the validation documents' metadata
  uv run projects/gpt/cli.py eval <run dir or checkpoint>...   score checkpoints: loss sets, grammar, zero-shot multiple choice; writes eval.json
  uv run projects/gpt/cli.py baseline --synth DIR [--model gpt2] [--limit N]  score a GPT-2-style Hugging Face causal LM (GPT-2 by default) on the text tasks, for comparison
  uv run projects/gpt/cli.py synth [--n 500] [--out DIR]       build the synthetic evaluation sets from the validation split, print a few items of each
  uv run projects/gpt/cli.py fit-lr [--group ...]              scaling study: the best learning rate per width, and a rule
  uv run projects/gpt/cli.py fit-scaling [--group ...]         scaling study: IsoFLOP profiles and the L(N, D) law of a ladder sweep
  uv run projects/gpt/cli.py check-anneal [--group ...]        scaling study: constant LR with EMA against an annealed LR
  uv run projects/gpt/cli.py fit-shape [--group ...]           scaling study: depth x width, MLP size, head size and context length at equal compute
  uv run projects/gpt/cli.py fit-optim [--group ...]           scaling study: weight decay, AdamW beta2, warmup and batch size at equal compute

`<command> --help` lists a command's flags. Later stages (sft, dpo, grpo) will be one command each, taking the
previous stage's checkpoint (`--base-ckpt`, `--sft-ckpt`). A run is a W&B run in the `gpt` project (group `pretrain`),
with local files in `<runs>/gpt/<run id>/`: `checkpoints/` (the best by val/loss, plus last.ckpt), `config.json`,
`csv/metrics.csv`.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import tyro
from config import AnnealConfig, BaselineConfig, Config, DescribeConfig, EvalConfig, LRFitConfig, MixConfig, OptimConfig, PrepareConfig, PrepareEvalsConfig, SampleConfig, ScalingConfig, ShapeConfig, SynthConfig
from data import GPTData, checkpoint_corpus, consumed, corpus_dir, corpus_root, load_meta, load_tokenizer
from model import Llama
from prepare import mix_corpus, prepare_corpus
from pretrain import LitGPT
from torchinfo import summary

from zoo.data.text import Shards
from zoo.training import load_module, make_trainer
from zoo.utils.device import get_device, seed_everything

PROJECT = "gpt"


RESUME_MUST_MATCH = (
    "dim n_layers aspect head_dim block_size multiple_of ff_mult tie_embeddings input_proj rope_theta norm_eps doc_mask global_layers window "
    "moe_experts moe_top_k moe_shared moe_expert_mult moe_first_dense moe_aux "
    "global_batch lr lr_width_exp weight_decay beta2 optimizer muon_lr muon_momentum lr_schedule warmup grad_clip ema seed"
).split()  # what a resumed run must share with its checkpoint: the model, the optimizer and the data order (the corpus may differ if it extends the checkpoint's, `check_prefix`)


def check_prefix(old: Path, new: Path) -> None:
    """A run may continue on a different corpus build only if the new one starts with the old: the same tokenizer, the same
    validation tokens, and the old training tokens as its first tokens (so every window the old run saw is a window of the
    new corpus, with the same contents)."""
    if old.resolve() == new.resolve():
        return
    if (old / "tokenizer.json").read_bytes() != (new / "tokenizer.json").read_bytes():
        raise SystemExit(f"--resume: the tokenizer of {new} differs from that of the checkpoint's corpus {old}")
    for split in ("validation", "train"):
        a, b = Shards(old / split), Shards(new / split)
        if len(a) > len(b) or (split == "validation" and len(a) != len(b)):
            raise SystemExit(f"--resume: the {split} split of {new} ({len(b):,} tokens) does not contain that of the checkpoint's corpus {old} ({len(a):,})")
        for i in range(0, len(a), 1 << 26):
            j = min(i + (1 << 26), len(a))  # the old corpus's range only: the new one goes on past it
            if not np.array_equal(a[i:j], b[i:j]):
                raise SystemExit(f"--resume: the {split} tokens of {new} differ from those of the checkpoint's corpus {old} (from token {i:,}): it is not an extension of it")


def resume_mismatches(old: dict, cfg: Config) -> list[str]:
    """The `RESUME_MUST_MATCH` flags whose value differs from the checkpoint's config `old`. A flag the checkpoint predates
    counts as its default, so a checkpoint made before `--moe-experts` existed is a dense model."""
    default = lambda f: Config.__dataclass_fields__[f].default
    return [f"--{f.replace('_', '-')}: checkpoint {old.get(f, default(f))!r}, now {getattr(cfg, f)!r}" for f in RESUME_MUST_MATCH if old.get(f, default(f)) != getattr(cfg, f)]


def resume_state(cfg: Config, root: Path) -> tuple[dict, list[dict]]:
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
    old_root = corpus_root(old["dataset"]) / old["corpus_build"] if old.get("corpus_build") else root  # the checkpoint's own dataset: a run may continue on an extension of it under another name
    check_prefix(old_root, root)
    if "stages" in order:
        return ckpt, order["stages"]
    n = (load_meta(cfg.dataset, "train", root=old_root)["length"] - 1) // cfg.block_size  # perm-v1: one stage over the checkpoint's own corpus
    return ckpt, [{"n": n, "seed": order["seed"], "count": order["windows_seen"]}]


def pretrain(cfg: Config) -> None:
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    root = corpus_root(cfg.dataset) / cfg.corpus_build if cfg.corpus_build else corpus_dir(cfg.dataset)  # --corpus-build pins a build, so a new `prepare` cannot change a queue of runs
    cfg.corpus_build = str(root.resolve().relative_to(corpus_root(cfg.dataset).resolve()))
    train_meta = load_meta(cfg.dataset, "train", root=root)
    val_meta = load_meta(cfg.dataset, "validation", root=root)
    # The corpus decides the vocabulary, so the config that is logged and saved in checkpoints is the one that ran.
    cfg.vocab_size, cfg.eot_id = train_meta["vocab_size"], train_meta["eot_id"]
    cfg.tokens_per_byte = val_meta["length"] / val_meta["num_bytes"]
    ckpt, stages = resume_state(cfg, root) if cfg.resume else (None, [])
    seen = consumed(stages)
    if cfg.max_flops or cfg.tokens_per_param:  # needs the vocabulary above: the output projection is part of the parameters and the FLOPs per token
        wanted = cfg.budget_wanted
        cfg.max_steps = cfg.budget_steps(train_meta["length"])
        if wanted > cfg.max_steps + cfg.val_every:
            print(f"WARNING: {f'max_flops {cfg.max_flops:.1e}' if cfg.max_flops else f'tokens_per_param {cfg.tokens_per_param:g}'} needs {wanted:,} steps but one pass over the {train_meta['length']:,}-token corpus is {cfg.max_steps:,}: capped, because more would repeat data (prepare a bigger corpus for a longer run)")
    if ckpt is not None:
        done = ckpt["global_step"]
        if cfg.max_steps <= done:
            raise SystemExit(f"--resume: the checkpoint is at step {done:,} and the budget is {cfg.max_steps:,} steps in total: raise --max-flops or --tokens-per-param (they are the run's total, not the extra)")
        print(f"Resuming {cfg.resume} at step {done:,} ({ckpt['tokens_seen']:,} tokens): {cfg.max_steps - done:,} more steps on {(train_meta['length'] - 1) // cfg.block_size - len(seen):,} unseen windows")
    if cfg.cooldown:
        start = cfg.max_steps - cfg.cooldown
        if cfg.lr_schedule != "constant" or start < cfg.warmup:
            raise SystemExit(f"--cooldown needs --lr-schedule constant and at most max_steps - warmup = {cfg.max_steps - cfg.warmup:,} steps (it is {cfg.cooldown:,})")
        if ckpt is not None and start != ckpt["global_step"]:
            raise SystemExit(f"--cooldown: the decay starts at step {start:,} (max_steps {cfg.max_steps:,} - cooldown {cfg.cooldown:,}) but the checkpoint is at step {ckpt['global_step']:,}: "
                             "a gap would run on at the peak LR, an overlap would jump the LR down at the resume. Set --max-flops so that the two match")
        print(f"LR: the peak until step {start:,}, then a linear decay to {cfg.min_lr_ratio:g} x peak over the last {cfg.cooldown:,} steps")
    tokens = cfg.max_steps * cfg.global_batch
    print(f"{cfg.dataset}: {train_meta['length']:,} train tokens; {cfg.n_layers} layers x {cfg.dim} wide, {cfg.n_params / 1e6:.2f}M parameters ({cfg.n_params_body / 1e6:.2f}M outside the embedding), peak lr {cfg.peak_lr:.2e}")
    if cfg.moe_experts:
        print(f"MoE: {len(cfg.moe_layers)} layers of {cfg.moe_shared} shared + {cfg.moe_experts} routed experts (top {cfg.moe_top_k}, hidden {cfg.moe_hidden} each); {cfg.n_params_active / 1e6:.2f}M parameters active per token, balance loss {cfg.moe_aux:g}")
    print(f"{cfg.global_batch:,} tokens per step ({cfg.grad_accum} micro-batches of {cfg.batch_size} x {cfg.block_size}); {cfg.max_steps:,} steps = {tokens:,} tokens = {tokens / cfg.n_params_active:.1f} per parameter = {tokens * cfg.train_flops_per_token:.2e} FLOPs")
    module = LitGPT(asdict(cfg))
    module.prev_stages, module.n_windows = stages, (train_meta["length"] - 1) // cfg.block_size
    summary(module.net, input_data=torch.zeros(1, cfg.block_size, dtype=torch.long), device="cpu", depth=2)

    trainer = make_trainer(
        cfg, PROJECT, stage="pretrain", monitor="val/loss", mode="min",
        val_check_interval=cfg.val_every * cfg.grad_accum, check_val_every_n_epoch=None,  # in micro-batches, across epochs
        accumulate_grad_batches=cfg.grad_accum,
        devices=cfg.devices, strategy="ddp" if cfg.devices > 1 else "auto",
    )  # fmt: skip
    trainer.fit(module, GPTData(cfg, root, seen=seen), ckpt_path=cfg.resume or None)
    # The corpus has no test split: the validation windows chose the checkpoint and are the final score.


def sample(cfg: SampleConfig) -> None:
    seed_everything(cfg.seed)
    device = get_device()
    module = load_module(LitGPT, cfg.ckpt, map_location=device).to(device)
    model_cfg = module.cfg
    tok = load_tokenizer(model_cfg.dataset, root=checkpoint_corpus(model_cfg))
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
    import synth as syn

    root = corpus_dir(cfg.dataset)
    tok = load_tokenizer(cfg.dataset)
    val_meta, train_meta = load_meta(cfg.dataset, "validation"), load_meta(cfg.dataset, "train")
    val = Shards(root / "validation", meta=val_meta)
    train = Shards(root / "train", meta=train_meta)
    val_ids = np.asarray(val[0 : len(val)], dtype=np.int64)
    train_ids = np.asarray(train[0 : min(len(train), syn.LM_TOKENS)], dtype=np.int64)
    docs = syn.documents(val_ids, val_meta["eot_id"], tok)
    sets, manifest = syn.build(docs=docs, val_ids=val_ids, train_ids=train_ids, tok=tok, meta=val_meta, n=cfg.n, seed=cfg.seed,
                               block_size=cfg.block_size, dataset=cfg.dataset, tokenizer=root / "tokenizer.json")
    for name, items in sets.items():
        syn.show(name, items, cfg.show)
    out = cfg.out or corpus_root(cfg.dataset) / "synthetic"
    syn.write(out, sets, manifest)
    print(f"\nwrote {len(sets)} sets and manifest.json to {out}")


def describe(cfg: DescribeConfig) -> None:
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
    summary(Llama(cfg).eval(), input_data=torch.zeros(1, cfg.block_size, dtype=torch.long), device="cpu", depth=3)


Command = (
    Annotated[PrepareConfig, tyro.conf.subcommand("prepare")]
    | Annotated[MixConfig, tyro.conf.subcommand("mix")]
    | Annotated[Config, tyro.conf.subcommand("pretrain")]
    | Annotated[DescribeConfig, tyro.conf.subcommand("describe")]
    | Annotated[SampleConfig, tyro.conf.subcommand("sample")]
    | Annotated[PrepareEvalsConfig, tyro.conf.subcommand("prepare-evals")]
    | Annotated[EvalConfig, tyro.conf.subcommand("eval")]
    | Annotated[SynthConfig, tyro.conf.subcommand("synth")]
    | Annotated[BaselineConfig, tyro.conf.subcommand("baseline")]
    | Annotated[LRFitConfig, tyro.conf.subcommand("fit-lr")]
    | Annotated[ScalingConfig, tyro.conf.subcommand("fit-scaling")]
    | Annotated[AnnealConfig, tyro.conf.subcommand("check-anneal")]
    | Annotated[ShapeConfig, tyro.conf.subcommand("fit-shape")]
    | Annotated[OptimConfig, tyro.conf.subcommand("fit-optim")]
)


def main(cmd: Command) -> None:
    match cmd:
        case PrepareConfig():
            prepare_corpus(cmd)
        case MixConfig():
            mix_corpus(cmd)
        case DescribeConfig():  # before Config: a subclass
            describe(cmd)
        case Config():
            pretrain(cmd)
        case SampleConfig():
            sample(cmd)
        case SynthConfig():
            synth(cmd)
        case BaselineConfig():
            from baseline import run_baseline

            run_baseline(cmd)
        case PrepareEvalsConfig():
            from evals import prepare_evals

            prepare_evals(cmd)
        case EvalConfig():
            from evals import run_eval

            run_eval(cmd)
        case LRFitConfig():
            from scaling import run_fit_lr  # numpy and matplotlib only: nothing to load for the other commands

            run_fit_lr(cmd)
        case ScalingConfig():
            from scaling import run_fit_scaling

            run_fit_scaling(cmd)
        case AnnealConfig():
            from scaling import run_check_anneal

            run_check_anneal(cmd)
        case ShapeConfig():
            from scaling import run_fit_shape

            run_fit_shape(cmd)
        case OptimConfig():
            from scaling import run_fit_optim

            run_fit_optim(cmd)


if __name__ == "__main__":
    main(tyro.cli(Command, description=__doc__))
