"""`sample` (a grid from a DiT checkpoint) and `mirror` (the figure that compares the two ways to make a mirrored latent)."""

from __future__ import annotations

import torch
from torchvision.utils import save_image

from config import MirrorConfig, SampleConfig
from data import Images, latent_dir
from module import LitDiT

from zoo.metrics import to_unit
from zoo.training import load_module
from zoo.utils.device import get_device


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
