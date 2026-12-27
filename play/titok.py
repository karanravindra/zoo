"""Question: does this baseline learn, and what val L1 and PSNR should a variant beat?

The TiTok image tokenizer from projects/dit (Yu et al., "An Image is Worth 32 Tokens",
arXiv:2406.07550) on AFHQ animal faces at 128 px, in plain PyTorch. It squeezes an image
into a few tokens that belong to no particular place in it, then rebuilds the image from
those alone. Trained on L1 only, so expect blurry fur (the project adds LPIPS).
To try an idea, copy the file (cp play/titok.py play/my_idea.py) and edit the model.

Run: uv run play/titok.py  (each run saves its metrics, a picture of reconstructions and
a copy of this file in play/results/titok/, named by start time; add --save to keep the
weights as a .pt). The first run downloads about 730 MB and keeps the images, resized,
in play/.data/afhq_128.pt (about 790 MB).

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
from torch.utils.flop_counter import FlopCounterMode
from torchvision.utils import save_image

SEED = 1
SIZE = 128  # image side in pixels
PATCH = 8  # pixels per patch side, a power of two (the decoder's head doubles up to it)
PATCHES = (SIZE // PATCH) ** 2
TOKENS = 64  # latent tokens per image
LATENT_DIM = 16  # numbers per latent token: 64 * 16 = 1,024 for 49,152 pixel values, 48x fewer
DIM = 64
HEADS = 4
BLOCKS = 1  # in the encoder, and again in the decoder
HEAD_DIM = 16  # channels while the decoder upsamples to pixels
BATCH = 32
STEPS = 2000
LR = 8e-4  # peak of the one-cycle schedule
WEIGHT_DECAY = 0.01
EVAL_EVERY = 200
VAL_SIZE = 500

HUB = "karanravindra/afhq"  # 14,630 train and 1,500 val images; its val split is our test set
DATA = Path(__file__).parent / ".data" / f"afhq_{SIZE}.pt"
RUN = time.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS = Path(__file__).parent / "results" / Path(__file__).stem / f"{RUN}.csv"


# ---------------------------------------------------------------------------
# TODO: your architecture idea goes here. Anything that maps images
# (B, 3, SIZE, SIZE) in [-1, 1] to reconstructions of the same shape works;
# nothing below needs to change. Keep TOKENS * LATENT_DIM fixed when comparing:
# a wider bottleneck reconstructs better whatever the architecture.
# ---------------------------------------------------------------------------


def learned(*shape):
    return nn.Parameter(0.02 * torch.randn(*shape))


class Attention(nn.Module):
    """Multi-head self-attention, not causal: patches and latents all see each other."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.out = nn.Linear(DIM, DIM)

    def forward(self, x):  # (B, T, DIM)
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, HEADS, DIM // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (B, HEADS, T, DIM // HEADS)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(B, T, DIM))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(DIM)
        self.attn = Attention()
        self.mlp_norm = nn.LayerNorm(DIM)
        self.mlp = nn.Sequential(
            nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM)
        )

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Encoder(nn.Module):
    """Learned latent tokens read the patches; only the latent tokens are kept."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, DIM, PATCH, stride=PATCH)
        self.pos = learned(1, PATCHES, DIM)
        self.latents = learned(1, TOKENS, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(DIM)
        self.out = nn.Linear(DIM, LATENT_DIM)

    def forward(self, x):  # (B, 3, SIZE, SIZE) -> (B, TOKENS, LATENT_DIM)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos
        latents = self.latents.expand(len(x), -1, -1)
        t = self.blocks(torch.cat([patches, latents], dim=1))  # (B, PATCHES + TOKENS, DIM)
        z = self.out(self.norm(t[:, PATCHES:]))
        return z.tanh()  # the bottleneck: continuous numbers in [-1, 1]


class Decoder(nn.Module):
    """One mask token per patch reads the latents; only the patches are kept."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(LATENT_DIM, DIM)
        self.latent_pos = learned(1, TOKENS, DIM)
        self.mask = learned(1, 1, DIM)  # the same vector at every patch; pos tells them apart
        self.pos = learned(1, PATCHES, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(DIM)
        # Patch features to pixels: double the resolution until a patch is PATCH pixels
        # wide. The 3x3 convs mix neighbouring patches, which hides the seams.
        layers = [nn.Conv2d(DIM, HEAD_DIM, 1), nn.SiLU()]
        scale = 1
        while scale < PATCH:
            layers += [
                nn.Conv2d(HEAD_DIM, 4 * HEAD_DIM, 3, padding=1),
                nn.PixelShuffle(2),  # (4 * HEAD_DIM, H, W) -> (HEAD_DIM, 2H, 2W)
                nn.SiLU(),
            ]
            scale *= 2
        self.head = nn.Sequential(*layers, nn.Conv2d(HEAD_DIM, 3, 3, padding=1))

    def forward(self, z):  # (B, TOKENS, LATENT_DIM) -> (B, 3, SIZE, SIZE)
        patches = (self.mask + self.pos).expand(len(z), -1, -1)
        latents = self.proj(z) + self.latent_pos
        t = self.blocks(torch.cat([patches, latents], dim=1))  # (B, PATCHES + TOKENS, DIM)
        t = self.norm(t[:, :PATCHES])
        grid = t.transpose(1, 2).reshape(len(z), DIM, SIZE // PATCH, SIZE // PATCH)
        return self.head(grid)


class TiTok(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):  # (B, 3, SIZE, SIZE) -> the same shape
        return self.decoder(self.encoder(x))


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


@torch.no_grad()
def evaluate(model, images):
    """Mean L1 (the training loss) and mean per-image PSNR in dB (higher is better)."""
    model.eval()
    l1, psnr = [], []
    for chunk in images.split(BATCH):
        x = to_float(chunk)
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            recon = model(x)
        recon = recon.float()  # the metrics in fp32
        l1.append((recon - x).abs().flatten(1).mean(1))
        # PSNR on pixels in [0, 1], as in zoo.metrics
        mse = ((recon.clamp(-1, 1) - x) / 2).square().flatten(1).mean(1)
        psnr.append(-10 * mse.clamp_min(1e-10).log10())
    model.train()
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
    parser.add_argument("--dev", action="store_true", help="fast dev run")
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
    model = TiTok()
    params = sum(p.numel() for p in model.parameters())
    flops = count_flops(model, torch.zeros(1, 3, SIZE, SIZE))
    print(f"{device}, {params:,} parameters, {TOKENS}x{LATENT_DIM} latent")
    print(f"{flops:,} forward FLOPs per image")

    if args.dev:
        return

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, total_steps=STEPS)

    # Batches have their own generator: a variant that draws more or fewer random
    # numbers at init still sees the same data, so val results are comparable.
    batch_rng = torch.Generator().manual_seed(SEED + 1)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, RESULTS.with_suffix(".py"))  # the code behind these numbers
    print(f"saving to {RESULTS}")
    with RESULTS.open("w", newline="") as f:
        csv.writer(f).writerow(
            ["step", "train_loss", "val_loss", "val_psnr", "test_loss", "test_psnr"]
        )

    losses = []
    for step in range(1, STEPS + 1):
        idx = torch.randint(len(train_x), (BATCH,), generator=batch_rng).to(device)
        x = to_float(train_x[idx])
        with torch.autocast(device, dtype=torch.bfloat16):  # the weights stay fp32
            recon = model(x)
        loss = F.l1_loss(recon.float(), x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())

        if step % EVAL_EVERY == 0 or step == STEPS:
            train_loss = torch.stack(losses).mean().item()  # since the last print
            val_loss, val_psnr = evaluate(model, val_x)
            print(f"step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}  psnr {val_psnr:.2f}")
            with RESULTS.open("a", newline="") as f:
                csv.writer(f).writerow([step, train_loss, val_loss, val_psnr, "", ""])
            losses = []

    # Once, after training. Choose between variants on val, not on this.
    test_loss, test_psnr = evaluate(model, test_x)
    print(f"test {test_loss:.4f}  psnr {test_psnr:.2f}")
    with RESULTS.open("a", newline="") as f:
        csv.writer(f).writerow([STEPS, "", "", "", test_loss, test_psnr])

    # Top row: val images. Bottom row: their reconstructions.
    model.eval()
    with torch.no_grad():
        x = to_float(val_x[:8])
        with torch.autocast(device, dtype=torch.bfloat16):
            recon = model(x)
        pairs = torch.cat([x, recon.float().clamp(-1, 1)])
    save_image((pairs.cpu() + 1) / 2, RESULTS.with_suffix(".png"), nrow=8)
    print(f"reconstructions in {RESULTS.with_suffix('.png')}")

    if args.save:
        weights = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(weights, RESULTS.with_suffix(".pt"))
        print(f"weights in {RESULTS.with_suffix('.pt')}")


if __name__ == "__main__":
    main()
