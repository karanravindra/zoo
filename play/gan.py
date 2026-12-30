"""Question: does a tiny GAN learn to make animal faces, and what val KID should a variant beat?

A small DCGAN (Radford et al., arXiv:1511.06434) on AFHQ at 128 px, in plain PyTorch,
with the hinge loss and spectral norm on the discriminator (Miyato et al.,
arXiv:1802.05957). The GAN losses don't say how good the images are, so runs are
compared on KID (Binkowski et al., arXiv:1801.01401): the distance between Inception
features of real and generated images, lower is better, here times 1000.
It also logs titok.py's columns (L1 as the loss, and PSNR). A GAN has no encoder, so
each image is reconstructed by searching for the noise whose picture is closest to it
in L1 (INVERT_STEPS of Adam). train_loss is that L1 on VAL_SIZE train images, not a
training loss. It measures what the generator can draw, after a search per image, so
it is not the same test as titok's one-pass reconstruction.
To try an idea, copy the file (cp play/gan.py play/my_idea.py) and edit the model.

Run: uv run play/gan.py  (each run saves its metrics, a picture of samples and a copy
of this file in play/results/gan/, named by start time; add --save to keep the weights
as a .pt). The first run downloads about 730 MB of images, kept resized in
play/.data/afhq_128.pt (about 790 MB, shared with titok.py), and the Inception weights.

Answer: not run yet
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.flop_counter import FlopCounterMode
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torchvision.utils import save_image

SEED = 1
SIZE = 128  # image side in pixels (the networks are built for 128)
Z_DIM = 128  # numbers of noise per image
WIDTH = 16  # channels at the 64x64 layer; they double each time the resolution halves
BATCH = 32
STEPS = 5000  # each step updates the discriminator once, then the generator once
LR = 2e-4
BETAS = (0.5, 0.999)  # Adam, as in DCGAN
EVAL_EVERY = 200
VAL_SIZE = 500
INVERT_STEPS = 200  # Adam steps on the noise to reconstruct an image
INVERT_LR = 0.05

HUB = "karanravindra/afhq"  # 14,630 train and 1,500 val images; its val split is our test set
DATA = Path(__file__).parent / ".data" / f"afhq_{SIZE}.pt"
RUN = time.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS = Path(__file__).parent / "results" / Path(__file__).stem / f"{RUN}.csv"


# ---------------------------------------------------------------------------
# TODO: your architecture idea goes here. A generator maps noise (B, Z_DIM) to
# images (B, 3, SIZE, SIZE) in [-1, 1]; a discriminator maps images to one score
# per image (B,), higher meaning more real. Nothing below needs to change.
# ---------------------------------------------------------------------------


def up(c_in, c_out):
    """Double the resolution."""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )


def down(c_in, c_out):
    """Halve the resolution."""
    return nn.Sequential(
        spectral_norm(nn.Conv2d(c_in, c_out, 4, stride=2, padding=1)),
        nn.LeakyReLU(0.2),
    )


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        w = WIDTH
        self.net = nn.Sequential(
            nn.ConvTranspose2d(Z_DIM, 16 * w, 4, bias=False),  # 1x1 -> 4x4
            nn.BatchNorm2d(16 * w),
            nn.ReLU(),
            up(16 * w, 8 * w),  # 8x8
            up(8 * w, 4 * w),  # 16x16
            up(4 * w, 2 * w),  # 32x32
            up(2 * w, w),  # 64x64
            nn.ConvTranspose2d(w, 3, 4, stride=2, padding=1),  # 128x128
            nn.Tanh(),
        )

    def forward(self, z):  # (B, Z_DIM) -> (B, 3, SIZE, SIZE)
        return self.net(z[:, :, None, None])


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        w = WIDTH
        self.net = nn.Sequential(
            down(3, w),  # 64x64
            down(w, 2 * w),  # 32x32
            down(2 * w, 4 * w),  # 16x16
            down(4 * w, 8 * w),  # 8x8
            down(8 * w, 16 * w),  # 4x4
            spectral_norm(nn.Conv2d(16 * w, 1, 4)),  # 1x1
        )

    def forward(self, x):  # (B, 3, SIZE, SIZE) -> (B,)
        return self.net(x).flatten()


# ---------------------------------------------------------------------------


def resize(image):
    """A PIL image of any size -> uint8 (3, SIZE, SIZE)."""
    image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


def load_data(device):
    """Return train, val and test images, uint8 (N, 3, SIZE, SIZE)."""
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        images = {}
        for split in ("train", "val"):
            print(f"downloading and resizing the {split} images of {HUB}")
            rows = load_dataset(HUB, split=split, streaming=True)
            images[split] = torch.stack([resize(row["image"]) for row in rows])
        # Rename only once complete, so a cut-off save is never reused.
        partial = DATA.with_suffix(".part")
        torch.save(images, partial)
        partial.replace(DATA)
    images = torch.load(DATA)
    x = images["train"]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))
    x = x[order].to(device)
    return x[VAL_SIZE:], x[:VAL_SIZE], images["val"].to(device)


def to_float(x):
    """uint8 pixels -> floats in [-1, 1]."""
    return x.float() / 127.5 - 1


def to_uint8(x):
    """Floats in [-1, 1] -> uint8 pixels."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


@torch.no_grad()
def features(inception, images):
    """uint8 images -> Inception features (N, 2048), in float64 on the CPU."""
    return torch.cat([inception(chunk)[0].cpu() for chunk in images.split(BATCH)]).double()


@torch.no_grad()
def generate(generator, z):
    """Noise (N, Z_DIM) -> uint8 images."""
    generator.eval()
    images = []
    for chunk in z.split(BATCH):
        with torch.autocast(chunk.device.type, dtype=torch.bfloat16):
            fake = generator(chunk)
        images.append(to_uint8(fake.float()))
    generator.train()
    return torch.cat(images)


def kid(real, fake):
    """Unbiased squared MMD between two sets of features, with the kernel
    k(a, b) = (a . b / dim + 1)^3."""

    def kernel(a, b):
        return (a @ b.T / a.shape[1] + 1) ** 3

    def mean_off_diagonal(k):  # leaving out k(a_i, a_i) is what makes it unbiased
        n = len(k)
        return (k.sum() - k.trace()) / (n * (n - 1))

    return (
        mean_off_diagonal(kernel(real, real))
        + mean_off_diagonal(kernel(fake, fake))
        - 2 * kernel(real, fake).mean()
    ).item()


def reconstruct(generator, images):
    """Mean L1 and mean per-image PSNR in dB between uint8 images and the closest
    pictures the generator can be steered to, by gradient descent on the noise."""
    generator.eval()
    generator.requires_grad_(False)
    rng = torch.Generator().manual_seed(SEED + 3)  # the same starting noise every time
    l1, psnr = [], []
    for chunk in images.split(BATCH):
        x = to_float(chunk)
        z = torch.randn(len(x), Z_DIM, generator=rng).to(x.device).requires_grad_()
        optimizer = torch.optim.Adam([z], lr=INVERT_LR)
        for _ in range(INVERT_STEPS):
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                recon = generator(z)
            # A sum over images, so that the batch size doesn't scale the gradient.
            loss = (recon.float() - x).abs().flatten(1).mean(1).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                recon = generator(z).float()
            l1.append((recon - x).abs().flatten(1).mean(1))
            # PSNR on pixels in [0, 1], as in titok.py
            mse = ((recon.clamp(-1, 1) - x) / 2).square().flatten(1).mean(1)
            psnr.append(-10 * mse.clamp_min(1e-10).log10())
    generator.requires_grad_(True)
    generator.train()
    return torch.cat(l1).mean().item(), torch.cat(psnr).mean().item()


def count_flops(model, x):
    """FLOPs of one forward pass (a multiply-add is 2). Call it while the model is on
    the CPU: on MPS the counter silently skips attention."""
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    model.train()
    return counter.get_total_flops()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="save the final weights (.pt)")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    train_x, val_x, test_x = load_data(device)
    G, D = Generator(), Discriminator()
    for name, model, x in (
        ("generator", G, torch.zeros(1, Z_DIM)),
        ("discriminator", D, torch.zeros(1, 3, SIZE, SIZE)),
    ):
        params = sum(p.numel() for p in model.parameters())
        flops = count_flops(model, x)
        print(f"{name}: {params:,} parameters, {flops:,} forward FLOPs per image")
    print(f"training on {device}")

    G, D = G.to(device), D.to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=LR, betas=BETAS)
    opt_d = torch.optim.Adam(D.parameters(), lr=LR, betas=BETAS)

    # Batches and noise have their own generators: a variant that draws more or fewer
    # random numbers at init still sees the same ones, so val results are comparable.
    batch_rng = torch.Generator().manual_seed(SEED + 1)

    def noise(n, rng=batch_rng):
        return torch.randn(n, Z_DIM, generator=rng).to(device)

    # The same noise at every evaluation.
    eval_rng = torch.Generator().manual_seed(SEED + 2)
    val_z = noise(VAL_SIZE, eval_rng)
    test_z = noise(len(test_x), eval_rng)

    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(device)
    val_features = features(inception, val_x)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, RESULTS.with_suffix(".py"))  # the code behind these numbers
    print(f"saving to {RESULTS}")
    with RESULTS.open("w", newline="") as f:
        csv.writer(f).writerow([
                "step", "train_loss", "val_loss", "val_psnr", "test_loss", "test_psnr",
                "d_loss", "g_loss", "val_kid", "test_kid",
            ])

    d_losses, g_losses, grids = [], [], []
    for step in range(1, STEPS + 1):
        idx = torch.randint(len(train_x), (BATCH,), generator=batch_rng).to(device)
        real = to_float(train_x[idx])
        flip = torch.rand(BATCH, 1, 1, 1, generator=batch_rng).to(device) < 0.5
        real = torch.where(flip, real.flip(-1), real)

        # Discriminator: push real scores above 1 and fake scores below -1. It runs in
        # fp32: on MPS, spectral norm fails under bf16 autocast.
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            fake = G(noise(BATCH))
        d_loss = F.relu(1 - D(real)).mean() + F.relu(1 + D(fake.float())).mean()
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        # Generator: raise the discriminator's score of new fakes.
        D.requires_grad_(False)
        with torch.autocast(device, dtype=torch.bfloat16):  # the weights stay fp32
            fake = G(noise(BATCH))
        g_loss = -D(fake.float()).mean()
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()
        D.requires_grad_(True)

        d_losses.append(d_loss.detach())
        g_losses.append(g_loss.detach())

        if step % EVAL_EVERY == 0 or step == STEPS:
            d_mean = torch.stack(d_losses).mean().item()  # since the last print
            g_mean = torch.stack(g_losses).mean().item()
            fake = generate(G, val_z)
            val_kid = 1000 * kid(val_features, features(inception, fake))
            train_loss, _ = reconstruct(G, train_x[:VAL_SIZE])
            val_loss, val_psnr = reconstruct(G, val_x)
            print(
                f"step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                f"psnr {val_psnr:.2f}  d {d_mean:.3f}  g {g_mean:.3f}  val KID {val_kid:.1f}"
            )
            with RESULTS.open("a", newline="") as f:
                csv.writer(f).writerow([step, train_loss, val_loss, val_psnr, "", "", d_mean, g_mean, val_kid, ""])
            # One row of samples per evaluation, the same noise in every row.
            grids.append(fake[:8].cpu())
            save_image(torch.cat(grids).float() / 255, RESULTS.with_suffix(".png"), nrow=8)
            d_losses, g_losses = [], []

    # Once, after training. Choose between variants on val, not on this.
    test_kid = 1000 * kid(
        features(inception, test_x), features(inception, generate(G, test_z))
    )
    test_loss, test_psnr = reconstruct(G, test_x)
    print(f"test {test_loss:.4f}  psnr {test_psnr:.2f}  KID {test_kid:.1f}")
    with RESULTS.open("a", newline="") as f:
        csv.writer(f).writerow([STEPS, "", "", "", test_loss, test_psnr, "", "", "", test_kid])
    print(f"samples in {RESULTS.with_suffix('.png')}")

    if args.save:
        weights = {
            "generator": {k: v.cpu() for k, v in G.state_dict().items()},
            "discriminator": {k: v.cpu() for k, v in D.state_dict().items()},
        }
        torch.save(weights, RESULTS.with_suffix(".pt"))
        print(f"weights in {RESULTS.with_suffix('.pt')}")


if __name__ == "__main__":
    main()
