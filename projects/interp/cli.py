"""Interp: sparse dictionaries (here a cross-layer transcoder) over our own models.

  uv run projects/interp/cli.py check --ckpt runs/gpt/<run id>/checkpoints/last.ckpt   load the gpt model, score it, one CLT step on CPU
  uv run projects/interp/cli.py clt --ckpt runs/gpt/<run id>/checkpoints/last.ckpt     train a CLT on its MLPs
  uv run projects/interp/cli.py features --ckpt runs/interp/<run id>/checkpoints/<best>.ckpt   what each feature responds to

`<command> --help` lists a command's flags. A `clt` run is a W&B run in the `interp` project (group `clt`), local files in
`<runs>/interp/<run id>/`: checkpoints/ (best by val/fvu, plus last.ckpt), config.json, csv/metrics.csv, wandb/.
"""

from dataclasses import asdict, dataclass
from typing import Annotated

import torch
import tyro
from config import Config
from data import CorpusData, FixedWindows, corpus_dir
from features import FeaturesConfig, run as features
from gptnet import load_gpt
from module import CLT, LitCLT

from zoo.training import make_trainer
from zoo.utils.device import seed_everything

PROJECT = "interp"


@dataclass
class CheckConfig:
    """Cheap sanity check, no training: the GPT's own loss on a few validation windows, and one CLT forward/backward on CPU."""

    ckpt: str = ""  # a gpt run's checkpoint
    use_ema: bool = True  # EMA weights rather than the live ones
    windows: int = 8  # validation windows to score
    n_latents: int = 256  # CLT features per layer for the throwaway CLT


def check(cfg: CheckConfig) -> None:
    gpt, g = load_gpt(cfg.ckpt, cfg.use_ema)
    block = min(g["block_size"], 256)
    val = FixedWindows(corpus_dir(g["dataset"]) / "validation", block, cfg.windows)
    w = torch.stack([val[i] for i in range(len(val))])
    with torch.no_grad():
        ce = torch.nn.functional.cross_entropy(gpt.logits(gpt(w[:, :-1])).flatten(0, 1), w[:, 1:].flatten())
    print(f"GPT: dim {g['dim']}, {g['n_layers']} layers, vocab {g['vocab_size']}, dataset {g['dataset']}: val loss {ce:.4f} ({cfg.windows} windows)")
    n_dec = gpt.n_layers * (gpt.n_layers + 1) // 2
    for f in (cfg.n_latents, 4096, 8192):
        print(f"  CLT with {f} features/layer: {(n_dec + gpt.n_layers) * f * gpt.dim / 1e6:.1f}M parameters ({n_dec} decoder blocks)")
    module = LitCLT(asdict(Config(ckpt=cfg.ckpt, use_ema=cfg.use_ema, n_latents=cfg.n_latents, k=8, block_size=block, dev=True)))
    loss = module.training_step(w[:2], 0)
    loss.backward()
    val_ce = module.replacement_ce(w[:2, :-1], w[:2, 1:], "clt")
    print(f"CLT step: loss {loss:.4f} (untrained: ~1), replacement CE {val_ce:.4f}")


def clt(cfg: Config) -> None:
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    module = LitCLT(asdict(cfg))
    print(f"CLT: {sum(p.numel() for p in module.clt.parameters()) / 1e6:.1f}M parameters over {module.lm.n_layers} layers")
    trainer = make_trainer(cfg, PROJECT, monitor="val/fvu", mode="min", val_check_interval=cfg.val_every, check_val_every_n_epoch=None)
    trainer.fit(module, CorpusData(cfg, module.gpt_cfg["dataset"]))


Command = Annotated[CheckConfig, tyro.conf.subcommand("check")] | Annotated[Config, tyro.conf.subcommand("clt")] | Annotated[FeaturesConfig, tyro.conf.subcommand("features")]


def main(cmd: Command) -> None:
    match cmd:
        case CheckConfig():
            check(cmd)
        case Config():
            clt(cmd)
        case FeaturesConfig():
            features(cmd)


if __name__ == "__main__":
    main(tyro.cli(Command, description=__doc__))
