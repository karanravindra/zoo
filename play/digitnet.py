"""Question: does this baseline learn, and what val accuracy should a variant beat?

The small CNN from projects/digitnet on MNIST, in plain PyTorch.
To try an idea, copy the file (cp play/digitnet.py play/my_idea.py) and edit the model.

Run: uv run play/digitnet.py  (each run saves its metrics and a copy of this file in
play/results/digitnet/, named by start time; add --save to keep the weights as a .pt)

Answer: not run yet
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision import datasets

SEED = 0
WIDTH = 8
KERNELS = (5, 7)
DROPOUT = 0
BATCH = 512
STEPS = 500
LR = 4e-4  # peak of the one-cycle schedule
WEIGHT_DECAY = 5e-4
EVAL_EVERY = 100
VAL_SIZE = 5000

DATA = Path(__file__).parent / ".data"
RUN = time.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS = Path(__file__).parent / "results" / Path(__file__).stem / f"{RUN}.csv"


# ---------------------------------------------------------------------------
# TODO: your architecture idea goes here. Anything that maps images
# (B, 1, 28, 28) to logits (B, 10) works; nothing below needs to change.
# ---------------------------------------------------------------------------


class ConvBlock(nn.Module):
    """Two convs, then a 2x2 max-pool that halves the image size."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, KERNELS[0], padding=KERNELS[0] // 2, bias=False)
        self.norm1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, KERNELS[1], padding=KERNELS[1] // 2, bias=False)
        self.norm2 = nn.BatchNorm2d(c_out)

    def forward(self, x):  # (B, c_in, H, W) -> (B, c_out, H // 2, W // 2)
        x = F.gelu(self.norm1(self.conv1(x)))
        x = F.gelu(self.norm2(self.conv2(x)))
        return F.max_pool2d(x, 2)


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = ConvBlock(1, WIDTH)
        self.block2 = ConvBlock(WIDTH, 2 * WIDTH)
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(2 * WIDTH, 10)

    def forward(self, x):  # (B, 1, 28, 28) -> (B, 10) logits
        x = self.block1(x)  # (B, WIDTH, 14, 14)
        x = self.block2(x)  # (B, 2 * WIDTH, 7, 7)
        x = x.mean(dim=(2, 3))  # average over positions: (B, 2 * WIDTH)
        return self.head(self.dropout(x))


# ---------------------------------------------------------------------------


def load_data(device):
    """Return train, val and test (images, labels)."""

    def load(train):
        mnist = datasets.MNIST(DATA, train=train, download=True)
        x = (mnist.data[:, None].float() / 255 - 0.1307) / 0.3081  # (N, 1, 28, 28)
        return x, mnist.targets

    x, y = load(train=True)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))
    x, y = x[order].to(device), y[order].to(device)
    test_x, test_y = load(train=False)
    return (
        (x[VAL_SIZE:], y[VAL_SIZE:]),
        (x[:VAL_SIZE], y[:VAL_SIZE]),
        (test_x.to(device), test_y.to(device)),
    )


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        logits = torch.cat([model(chunk) for chunk in x.split(BATCH)])
    logits = logits.float()  # the loss in fp32
    model.train()
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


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
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = load_data(device)
    model = DigitNet()
    params = sum(p.numel() for p in model.parameters())
    flops = count_flops(model, torch.zeros(1, 1, 28, 28))
    print(f"{device}, {params:,} parameters")
    print(f"{flops:,} forward FLOPs per image")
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
            ["step", "train_loss", "val_loss", "val_acc", "test_loss", "test_acc"]
        )

    losses = []
    for step in range(1, STEPS + 1):
        idx = torch.randint(len(train_x), (BATCH,), generator=batch_rng).to(device)
        with torch.autocast(device, dtype=torch.bfloat16):  # the weights stay fp32
            logits = model(train_x[idx])
        loss = F.cross_entropy(logits.float(), train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())

        if step % EVAL_EVERY == 0 or step == STEPS:
            train_loss = torch.stack(losses).mean().item()  # since the last print
            val_loss, val_acc = evaluate(model, val_x, val_y)
            print(f"step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}  acc {val_acc:.2%}")
            with RESULTS.open("a", newline="") as f:
                csv.writer(f).writerow([step, train_loss, val_loss, val_acc, "", ""])
            losses = []

    # Once, after training. Choose between variants on val, not on this.
    test_loss, test_acc = evaluate(model, test_x, test_y)
    print(f"test {test_loss:.4f}  acc {test_acc:.2%}")
    with RESULTS.open("a", newline="") as f:
        csv.writer(f).writerow([STEPS, "", "", "", test_loss, test_acc])

    if args.save:
        weights = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(weights, RESULTS.with_suffix(".pt"))
        print(f"weights in {RESULTS.with_suffix('.pt')}")


if __name__ == "__main__":
    main()
