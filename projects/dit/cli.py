"""DiT: a latent diffusion transformer on AFHQv2 at 512 px, trained as a rectified flow in a frozen VAE's latent space.

  uv run --group dit projects/dit/cli.py prepare                       encode the images with the VAE (once)
  uv run --group dit projects/dit/cli.py faces                         CelebA-HQ + FFHQ as one image folder (`--dataset faces_256` elsewhere)
  uv run --group dit projects/dit/cli.py images [--size 256]           decode the images to a uint8 array once (for `ae`)
  uv run --group dit projects/dit/cli.py ae [flags]                    train our own tokenizer (a TiTok-style ViT autoencoder) on the pixels
  uv run --group dit projects/dit/cli.py rfid [--runs ID ...]          score tokenizer runs by rFID on the test split (backfill)
  uv run --group dit projects/dit/cli.py train [flags]                 train the DiT (--cond none|class|class+tags)
  uv run --group dit projects/dit/cli.py sample <checkpoint> [flags]   generate a grid of animals
  uv run --group dit projects/dit/cli.py bench [ae flags]              time the tokenizer's training step (CUDA), into a CSV
  uv run --group dit projects/dit/cli.py mirror                        the figure comparing exact and flipped mirrored latents

`<command> --help` lists a command's flags. Training runs are W&B runs in the `dit` project, with local files in
`<runs>/dit/<run id>/`: `checkpoints/` (the best, plus last.ckpt), `config.json`, `csv/metrics.csv`.
"""

from dataclasses import asdict
from typing import Annotated

import torch
import tyro
from torchinfo import summary

from ae import LitAE
from commands.bench import bench
from commands.prepare import export_faces, prepare_latents, prepare_pixels, resolve_vae
from commands.rfid import rfid
from commands.sample import mirror, sample
from config import AEConfig, BenchConfig, Config, FacesConfig, MirrorConfig, PixelsConfig, PrepareConfig, RFIDConfig, SampleConfig, check_train
from data import ImageData, LatentData, latent_dir, load_meta, load_tags
from layers.moe import MoE
from module import LitDiT

from zoo.training import make_trainer
from zoo.utils.device import seed_everything

PROJECT = "dit"
AE_PROJECT = "dit-ae"  # the tokenizer runs have their own W&B project (and runs/ folder)


def prepare(cfg: PrepareConfig) -> None:
    cfg.vae = resolve_vae(cfg.vae)
    prepare_latents(cfg)


def faces(cfg: FacesConfig) -> None:
    export_faces(cfg)


def images(cfg: PixelsConfig) -> None:
    prepare_pixels(cfg)


def ae(cfg: AEConfig) -> None:
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    module = LitAE(asdict(cfg))
    moes = [m for m in module.net.modules() if isinstance(m, MoE)]
    heads = [m for m in module.net.modules() if getattr(m, "refine_impl", None) is not None]
    impls, head_impls = [m.impl for m in moes], [m.refine_impl for m in heads]
    for m in moes:  # the summary runs on the CPU in fp32, where the Triton kernels cannot
        m.impl = "dense"
    for m in heads:
        m.refine_impl = "cudnn"
    summary(module.net, input_data=torch.randn(2, 3, cfg.size, cfg.size), device="cpu", depth=2)
    for m, impl in zip(moes, impls):
        m.impl = impl
    for m, impl in zip(heads, head_impls):
        m.refine_impl = impl
    trainer = make_trainer(cfg, AE_PROJECT, stage="ae", monitor="val/loss", mode="min")
    datamodule = ImageData(cfg)
    trainer.fit(module, datamodule=datamodule)
    if not cfg.dev:
        trainer.test(module, datamodule=datamodule, ckpt_path="best")


def train(cfg: Config) -> None:
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    cfg.sizes = sorted(set(cfg.sizes), reverse=True)  # the largest first: its validation loss picks the checkpoint
    cfg.vae = resolve_vae(cfg.vae)
    meta = load_meta(cfg.vae, cfg.sizes[0], cfg.dataset)
    tokens = meta.get("layout") == "tokens"  # a tokenizer's 1D tokens stored as a grid: its order is learned, not an image layout
    check_train(cfg, tokens)
    cfg.learned_pos = cfg.learned_pos or tokens
    cfg.latent_channels, cfg.class_names = meta["latent_channels"], meta["classes"]
    cfg.downsample = cfg.sizes[0] // meta["latent_size"]
    for size in cfg.sizes[1:]:
        other = load_meta(cfg.vae, size, cfg.dataset)
        if other["latent_channels"] != cfg.latent_channels or size // other["latent_size"] != cfg.downsample:
            raise SystemExit(f"the {size} px cache does not match the {cfg.sizes[0]} px one (channels, downsampling)")
    tags = None
    if cfg.cond == "class+tags":
        import polars as pl

        paths = pl.read_parquet(latent_dir(cfg.vae, cfg.sizes[0], cfg.dataset) / "index.parquet")["path"].to_list()
        tags, cfg.tag_vocab = load_tags(cfg.tagger, paths, cfg.tag_min_count, cfg.dataset)
    module = LitDiT(asdict(cfg))
    b, c, s = cfg.batch_size, cfg.latent_channels, cfg.sizes[0] // cfg.downsample
    inputs = (torch.randn(b, c, s, s), torch.rand(b), torch.zeros(b, dtype=torch.long))
    if module.use_tags:
        inputs += (torch.zeros(b, len(cfg.tag_vocab)),)
    summary(module.dit, input_data=inputs, device="cpu", depth=1)

    trainer = make_trainer(cfg, PROJECT, stage=cfg.cond, monitor="val/loss", mode="min", check_val_every_n_epoch=cfg.val_every)
    datamodule = LatentData(cfg, tags)
    trainer.fit(module, datamodule)
    # Score the test set once, with the checkpoint chosen on validation (a dev run keeps none: final weights).
    trainer.test(module, datamodule, ckpt_path=None if cfg.dev else "best")


Command = (
    Annotated[PrepareConfig, tyro.conf.subcommand("prepare")]
    | Annotated[FacesConfig, tyro.conf.subcommand("faces")]
    | Annotated[PixelsConfig, tyro.conf.subcommand("images")]
    | Annotated[AEConfig, tyro.conf.subcommand("ae")]
    | Annotated[BenchConfig, tyro.conf.subcommand("bench")]
    | Annotated[RFIDConfig, tyro.conf.subcommand("rfid")]
    | Annotated[Config, tyro.conf.subcommand("train")]
    | Annotated[SampleConfig, tyro.conf.subcommand("sample")]
    | Annotated[MirrorConfig, tyro.conf.subcommand("mirror")]
)


def main(cmd: Command) -> None:
    match cmd:
        case PrepareConfig():
            prepare(cmd)
        case FacesConfig():
            faces(cmd)
        case PixelsConfig():
            images(cmd)
        case BenchConfig():  # before AEConfig: it extends it
            bench(cmd)
        case AEConfig():
            ae(cmd)
        case RFIDConfig():
            rfid(cmd)
        case Config():
            train(cmd)
        case SampleConfig():
            sample(cmd)
        case MirrorConfig():
            mirror(cmd)


if __name__ == "__main__":
    main(tyro.cli(Command, description=__doc__))
