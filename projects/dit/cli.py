"""DiT: a latent diffusion transformer on AFHQv2 at 512 px, trained as a rectified flow in a frozen VAE's latent space.

  uv run --group dit projects/dit/cli.py prepare                       encode the images with the VAE (once)
  uv run --group dit projects/dit/cli.py faces                         CelebA-HQ + FFHQ as one image folder (`--dataset faces_256` elsewhere)
  uv run --group dit projects/dit/cli.py images [--size 256]           decode the images to a uint8 array once (for `ae`)
  uv run --group dit projects/dit/cli.py ae [flags]                    train our own tokenizer (a TiTok-style ViT autoencoder) on the pixels
  uv run --group dit projects/dit/cli.py rfid [--runs ID ...]          score tokenizer runs by rFID on the test split (backfill)
  uv run --group dit projects/dit/cli.py train [flags]                 train the DiT (--cond none|class|class+tags)
  uv run --group dit projects/dit/cli.py sample <checkpoint> [flags]   generate a grid of animals

`<command> --help` lists a command's flags. Training runs are W&B runs in the `dit` project, with local files in
`<runs>/dit/<run id>/`: `checkpoints/` (the best, plus last.ckpt), `config.json`, `csv/metrics.csv`.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import torch
import tyro
from torchinfo import summary
from torchvision.utils import save_image

from ae import MoE, LitAE
from bench import bench
from config import AEConfig, BenchConfig, Config, FacesConfig, MirrorConfig, PixelsConfig, PrepareConfig, RFIDConfig, SampleConfig
from data import Images, ImageData, LatentData, export_faces, is_ae_ckpt, latent_dir, load_meta, load_tags, prepare_latents, prepare_pixels
from module import LitDiT

from zoo.metrics import to_unit
from zoo.training import load_module, make_trainer
from zoo.utils.device import get_device, seed_everything

PROJECT = "dit"
AE_PROJECT = "dit-ae"  # the tokenizer runs have their own W&B project (and runs/ folder)


def resolve_vae(vae: str) -> str:
    """An `ae` checkpoint is named by its absolute path (what a DiT checkpoint remembers); a Hub id is left alone."""
    if not is_ae_ckpt(vae):
        return vae
    if not Path(vae).is_file():
        raise SystemExit(f"{vae}: no such checkpoint")
    return str(Path(vae).resolve())


def prepare(cfg: PrepareConfig) -> None:
    cfg.vae = resolve_vae(cfg.vae)
    prepare_latents(cfg)


def faces(cfg: FacesConfig) -> None:
    export_faces(cfg)


def images(cfg: PixelsConfig) -> None:
    prepare_pixels(cfg)


def push_rfid(d, project: str, scores: dict, ckpt: str) -> None:
    """Write a run's test metrics (`test/rfid`, `test/l1`...) into its W&B summary (the run must exist there); a failure is printed, and `rfid.json` has them."""
    try:
        import wandb

        with wandb.init(project=project, id=d.name, resume="must", dir=str(d)) as run:
            run.summary.update(scores)
            run.summary["test/rfid_ckpt"] = ckpt
    except Exception as e:  # noqa: BLE001
        print(f"{d.name}: not written to W&B ({type(e).__name__}: {str(e)[:120]}); rfid.json has it")


def rfid(cfg: RFIDConfig) -> None:
    import json
    from dataclasses import fields

    from rfid import FeatureStats, Inception, frechet_distance
    import torch.nn.functional as F
    from ae import edge_loss, hf_power

    from zoo.metrics import psnr, ssim

    from zoo.paths import RUNS_ROOT
    from zoo.training import EMA

    device = get_device()
    dirs = [d for d in sorted(RUNS_ROOT.glob("*/*")) if (d / "config.json").exists() and json.loads((d / "config.json").read_text()).get("stage") == "ae"]
    if cfg.runs:
        dirs = [d for d in dirs if d.name in cfg.runs]
        missing = set(cfg.runs) - {d.name for d in dirs}
        if missing:
            raise SystemExit(f"no ae run with id {sorted(missing)} under {RUNS_ROOT}")
    autocast = torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")  # Lightning's bf16-mixed wraps `test_step`: the same precision, so these numbers match the ones `ae` logs (SSIM notably: the net's bf16 output rounding costs it)
    inception, real, results = Inception(device), {}, []
    for d in dirs:
        meta = json.loads((d / "config.json").read_text())
        ckpts = [d / "checkpoints" / "last.ckpt"] if cfg.last else sorted((d / "checkpoints").glob("epoch=*.ckpt"), key=lambda p: int(p.stem.split("-")[0].split("=")[1]))  # by epoch number, not by name ("epoch=10" sorts before "epoch=4")
        if not ckpts or not ckpts[-1].exists():
            print(f"{d.name}: no checkpoint, skipped")
            continue
        ckpt = ckpts[-1]
        saved = d / "rfid.json"
        if saved.exists() and json.loads(saved.read_text()).get("ckpt") == ckpt.name and "test/hf_power" in json.loads(saved.read_text()) and not cfg.rescore:  # scored already (maybe with --no-wandb): only push it
            row = json.loads(saved.read_text())
            if cfg.wandb:
                push_rfid(d, meta["project"], {k: v for k, v in row.items() if k.startswith("test/")}, ckpt.name)
            results.append(row)
            print(f"{d.name} {row['name'] or '-':<14} {ckpt.name:<28} rFID {row['test/rfid']:7.2f}  (saved)")
            continue
        known = {f.name for f in fields(AEConfig)}
        run_cfg = AEConfig(**{k: v for k, v in meta["config"].items() if k in known})
        run_cfg.batch_size, run_cfg.num_workers, run_cfg.dev = cfg.batch_size, 4, True
        module = LitAE(asdict(run_cfg))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        module.load_state_dict(state["state_dict"])
        try:
            EMA.load_from_checkpoint(ckpt).load_into(module)
        except KeyError:
            pass
        if not all(torch.isfinite(p).all() for p in module.parameters()):
            print(f"{d.name}: non-finite weights (a diverged run), skipped")
            continue
        module.to(device).eval()
        key = (run_cfg.dataset, run_cfg.size)
        if key not in real:  # the real test images' statistics, once per dataset and resolution
            dm = ImageData(run_cfg)
            dm.setup()
            stats = FeatureStats(device)
            for batch in dm.test_dataloader():
                with torch.no_grad(), autocast:
                    stats.update(inception(batch.to(device).float() / 127.5 - 1))
            real[key] = stats
        fake = FeatureStats(device)
        dm = ImageData(run_cfg)
        dm.setup()
        sums, n = {}, 0
        for batch in dm.test_dataloader():  # the metrics of `LitAE._eval_step` (per-image means over the split) and the Inception statistics, from one forward pass
            with torch.no_grad(), autocast:
                x = batch.to(device).float() / 127.5 - 1
                out = module.net(x).float()
                recon = out.clamp(-1, 1)
                got = {"l1": F.l1_loss(recon, x), "psnr": psnr(recon, x).mean(), "ssim": ssim(recon, x).mean(), "edge": edge_loss(recon, x), "hf_power": hf_power(recon, x)}
                got["loss"] = run_cfg.l1_weight * got["l1"]
                if run_cfg.lpips_net != "none":
                    got["lpips"] = module.lpips()(recon, x).mean()
                    got["loss"] = got["loss"] + run_cfg.lpips_weight * got["lpips"]
                for k, v in got.items():
                    sums[k] = sums.get(k, 0.0) + v.item() * len(x)
                n += len(x)
                fake.update(inception(out))
        score = frechet_distance(real[key], fake)
        scores = {f"test/{k}": v / n for k, v in sums.items()} | {"test/rfid": score}
        row = {"run": d.name, "name": run_cfg.name, "project": meta["project"], "ckpt": ckpt.name, "images": fake.n} | scores
        (d / "rfid.json").write_text(json.dumps(row, indent=2))
        if cfg.wandb:
            push_rfid(d, meta["project"], scores, ckpt.name)
        results.append(row)
        print(f"{d.name} {run_cfg.name or '-':<14} {ckpt.name:<28} rFID {score:7.2f}")
    print(f"\n{len(results)} runs scored (test split, {results[0]['images'] if results else 0} images)")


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
    if meta.get("layout") == "tokens":  # a tokenizer's 1D tokens stored as a grid: its order is learned, not an image layout
        if cfg.rope:
            raise SystemExit("--rope assumes an image grid; the latents here are a tokenizer's 1D tokens (drop --rope)")
        if len(cfg.sizes) > 1:
            raise SystemExit("a tokenizer has a fixed token count: train on its one resolution (--sizes 256)")
        cfg.learned_pos = True
    cfg.latent_channels, cfg.class_names = meta["latent_channels"], meta["classes"]
    cfg.downsample = cfg.sizes[0] // meta["latent_size"]
    for size in cfg.sizes[1:]:
        other = load_meta(cfg.vae, size, cfg.dataset)
        if other["latent_channels"] != cfg.latent_channels or size // other["latent_size"] != cfg.downsample:
            raise SystemExit(f"the {size} px cache does not match the {cfg.sizes[0]} px one (channels, downsampling)")
    tags = None
    if cfg.cond == "class+tags":
        if not cfg.tagger:
            raise SystemExit("--cond class+tags needs --tagger <the tagger dataset's name>")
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


def sample(cfg: SampleConfig) -> None:
    device = get_device()
    dit = load_module(LitDiT, cfg.ckpt).to(device)
    names = dit.cfg.class_names
    classes = [names.index(n) for n in (cfg.classes or names)]
    y = torch.tensor(classes, device=device).repeat_interleave(cfg.per_class)
    tags = None
    if cfg.tags:
        vocab = dit.cfg.tag_vocab
        if not dit.use_tags or any(t not in vocab for t in cfg.tags):
            raise SystemExit(f"this checkpoint's tags are {vocab if dit.use_tags else 'none (not a class+tags model)'}")
        tags = torch.zeros(len(y), len(vocab), device=device)
        tags[:, [vocab.index(t) for t in cfg.tags]] = 1
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    c = dit.cfg
    side = (cfg.size or c.sizes[0]) // c.downsample
    noise = torch.randn(len(y), c.latent_channels, side, side, device=device, generator=g)
    scales = cfg.cfgs or [cfg.cfg]
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    for scale in scales:
        images = dit.generate(y, tags, cfg.steps, scale, noise, sampler=cfg.sampler, t_shift=cfg.t_shift, cfg_start=cfg.cfg_start, cfg_end=cfg.cfg_end)
        out = cfg.out if len(scales) == 1 else cfg.out.with_name(f"{cfg.out.stem}_cfg{scale:g}{cfg.out.suffix}")
        save_image(to_unit(images), out, nrow=cfg.per_class, padding=2)
        print(f"Wrote {out} (from {cfg.ckpt}" + (f", guidance {scale:g})" if len(scales) > 1 else ")"))


@torch.no_grad()
def mirror(cfg: MirrorConfig) -> None:
    """Figure: for a few images, the mirrored picture reconstructed from the encoder run on the flipped image (exact), and from the flipped latent."""
    import math

    import polars as pl
    from diffusers import AutoencoderDC

    from zoo.plot import plt

    index = pl.read_parquet(latent_dir(cfg.vae) / "index.parquet").filter(pl.col("split") == "train")
    paths = [p for label in range(3) for p in index.filter(pl.col("label") == label)["path"].head(cfg.per_class)]
    device = get_device()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.dtype]
    ae = AutoencoderDC.from_pretrained(cfg.vae, torch_dtype=dtype).to(device).eval()
    images = Images(paths)
    x = torch.stack([images[i] for i in range(len(paths))]).to(device).to(dtype) / 127.5 - 1
    target = x.flip(-1)
    z = ae.encoder(x)
    exact = ae.decode(ae.encoder(target)).sample.float().clamp(-1, 1)  # the encoder run on the mirrored image
    flipped = ae.decode(z.flip(-1)).sample.float().clamp(-1, 1)  # the original's latent, flipped
    psnr = lambda r, t: [10 * math.log10(4 / (a - b).square().mean().item()) for a, b in zip(r, t.float())]
    p_exact, p_flip = psnr(exact, target), psnr(flipped, target)

    to_img = lambda t: to_unit(t).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    fig, axes = plt.subplots(len(paths), 4, figsize=(14, 3.5 * len(paths)), squeeze=False)
    for r in range(len(paths)):
        panels = [(target[r].float(), "mirrored image"), (exact[r], f"encode(mirror): {p_exact[r]:.1f} dB"),
                  (flipped[r], f"flip(encode(image)): {p_flip[r]:.1f} dB"), ((exact[r] - flipped[r]).abs().mul(4).sub(1).clamp(-1, 1), "|difference| x4 (mid-grey = 0)")]
        for c, (img, title) in enumerate(panels):
            axes[r, c].imshow(to_img(img))
            axes[r, c].set_title(title, fontsize=11)
            axes[r, c].axis("off")
    fig.tight_layout()
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.out, dpi=110)
    print(f"mean PSNR against the mirrored image: encode(mirror) {sum(p_exact) / len(p_exact):.2f} dB, flip(encode(image)) {sum(p_flip) / len(p_flip):.2f} dB")
    print(f"Wrote {cfg.out}")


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
