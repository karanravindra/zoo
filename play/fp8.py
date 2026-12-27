"""Question: what does fp8 in the forward and backward pass cost in val loss, against bf16?

play/gpt.py with the linear layers of its blocks in simulated fp8. Every number is rounded
exactly as fp8 would store it, but the matmuls run in bf16: this shows what fp8 does to
the loss, not its speed. Embeddings, norms, attention scores and the output layer stay bf16.
To try something, edit VARIANTS (or add a format to FORMATS). One run trains every variant
on the same init and data, and prints them side by side.

Run: uv run play/fp8.py  (each run saves its losses and a copy of this file in
play/results/fp8/, named by start time; add --save to keep the weights as a .pt)

Answer: not run yet
"""

import argparse
import csv
import shutil
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

SEED = 0
BLOCKS = 4
HEADS = 4
DIM = 64
CONTEXT = 128
BATCH = 64
STEPS = 1000
LR = 1e-3
EVAL_EVERY = 250
EVAL_BATCHES = 50

# name: (mantissa bits, exponent of the smallest normal number, largest number)
FORMATS = {
    "e4m3": (3, -6, 448.0),  # more precision: the usual choice for weights and activations
    "e5m2": (2, -14, 57344.0),  # more range: the usual choice for gradients
}
# name: formats of (weights, activations, gradients); None leaves that one in bf16
VARIANTS = {
    "bf16": (None, None, None),  # the baseline, the same model as play/gpt.py
    "fp8": ("e4m3", "e4m3", "e5m2"),
    "fp8 forward only": ("e4m3", "e4m3", None),
    "fp8 backward only": (None, None, "e5m2"),
}

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA = Path(__file__).parent / ".data" / "tinyshakespeare.txt"
RUN = time.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS = Path(__file__).parent / "results" / Path(__file__).stem / f"{RUN}.csv"


METAL = """
#include <metal_stdlib>
using namespace metal;
kernel void round_fp(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                     constant int& mbits [[buffer(2)]], constant int& emin [[buffer(3)]],
                     constant float& top [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  float v = clamp(x[i], -top, top);
  int e = max(int((as_type<uint>(v) >> 23) & 255) - 127, emin);  // |v| is in [2^e, 2^(e+1))
  out[i] = ldexp(rint(ldexp(v, mbits - e)), e - mbits);  // neighbours are 2^(e - mbits) apart
}
"""
metal = torch.mps.compile_shader(METAL) if torch.backends.mps.is_available() else None


def round_fp(x, mbits, emin, top):
    """fp32 -> the nearest number of a smaller float format, still stored as fp32."""
    if x.is_mps:  # the same maths as below, 5 to 10 times faster
        out = torch.empty_like(x)
        metal.round_fp(x.contiguous(), out, mbits, emin, top, threads=x.numel())
        return out
    x = x.clamp(-top, top)
    e = (torch.frexp(x).exponent - 1).clamp_min(emin)  # |x| is in [2^e, 2^(e+1))
    step = torch.exp2((e - mbits).float())  # neighbours are this far apart
    return (x / step).round() * step


def quantize(x, fmt):
    """Scale x to fill the format's range, round it, and scale it back."""
    if fmt is None:
        return x
    mbits, emin, top = FORMATS[fmt]
    y = x.float().contiguous()
    # One scale per tensor, a power of two, so that scaling itself never rounds.
    scale = torch.exp2((top / y.abs().amax().clamp_min(1e-30)).log2().floor())
    return (round_fp(y * scale, mbits, emin, top) / scale).to(x.dtype)


class QuantizeForward(torch.autograd.Function):
    """Rounds on the way forward; the gradient passes straight through."""

    @staticmethod
    def forward(ctx, x, fmt):
        return quantize(x, fmt)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class QuantizeBackward(torch.autograd.Function):
    """Does nothing on the way forward; rounds the gradient on the way back."""

    @staticmethod
    def forward(ctx, x, fmt):
        ctx.fmt = fmt
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return quantize(grad, ctx.fmt), None


class FP8Linear(nn.Linear):
    """y = x w^T, with all three matmuls of training on rounded numbers: the forward
    x w^T, and the backward grad_x = g w and grad_w = g^T x."""

    formats = (None, None, None)  # weights, activations, gradients; set by set_formats

    def forward(self, x):  # (..., in) -> (..., out)
        w_fmt, x_fmt, g_fmt = self.formats
        w = QuantizeForward.apply(self.weight, w_fmt)
        x = QuantizeForward.apply(x, x_fmt)
        y = QuantizeBackward.apply(F.linear(x, w), g_fmt)
        return y if self.bias is None else y + self.bias.to(y.dtype)


def set_formats(model, formats):
    for layer in model.modules():
        if isinstance(layer, FP8Linear):
            layer.formats = formats


class Attention(nn.Module):
    """Causal multi-head self-attention."""

    def __init__(self):
        super().__init__()
        self.qkv = FP8Linear(DIM, 3 * DIM, bias=False)
        self.out = FP8Linear(DIM, DIM, bias=False)

    def forward(self, x):  # (B, T, DIM)
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, HEADS, DIM // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (B, HEADS, T, DIM // HEADS)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, DIM))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.RMSNorm(DIM)
        self.attn = Attention()
        self.mlp_norm = nn.RMSNorm(DIM)
        self.mlp = nn.Sequential(
            FP8Linear(DIM, 4 * DIM), nn.GELU(), FP8Linear(4 * DIM, DIM)
        )

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, DIM)
        self.pos = nn.Embedding(CONTEXT, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, vocab_size, bias=False)
        # Small weights: the default N(0, 1) embeddings would swamp what the blocks
        # add, and a small head starts the loss near a uniform guess, ln(vocab_size).
        for layer in (self.tok, self.pos, self.head):
            nn.init.normal_(layer.weight, std=0.02)

    def forward(self, idx):  # (B, T) token ids -> (B, T, vocab_size) logits
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.norm(self.blocks(x)))


def load_data():
    """Return the vocabulary and the 90/10 train/val token ids."""
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        # Rename only once complete, so a cut-off download is never reused.
        partial = DATA.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(DATA)
    text = DATA.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text])
    split = int(0.9 * len(ids))
    return chars, ids[:split], ids[split:]


def get_batch(ids, rng, device):
    starts = torch.randint(len(ids) - CONTEXT, (BATCH,), generator=rng)
    chunk = ids[starts[:, None] + torch.arange(CONTEXT + 1)].to(device)
    return chunk[:, :-1], chunk[:, 1:]  # inputs, next-char targets


def loss_fn(model, x, y):
    with torch.autocast(x.device.type, dtype=torch.bfloat16):  # the weights stay fp32
        logits = model(x)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())


def count_flops(model, x):
    """FLOPs of one forward pass (a multiply-add is 2). Call it while the model is on
    the CPU: on MPS the counter silently skips attention."""
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    model.train()
    return counter.get_total_flops()


def train(name, vocab_size, train_ids, val_batches, device):
    """Train one variant from the same init on the same batches. Return its model and
    final val loss."""
    torch.manual_seed(SEED)
    model = GPT(vocab_size).to(device)
    set_formats(model, VARIANTS[name])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    train_rng = torch.Generator().manual_seed(SEED)

    losses = []
    for step in range(1, STEPS + 1):
        loss = loss_fn(model, *get_batch(train_ids, train_rng, device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())

        if step % EVAL_EVERY == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                val_losses = [loss_fn(model, x, y) for x, y in val_batches]
            model.train()
            train_loss = torch.stack(losses).mean().item()  # since the last print
            val_loss = torch.stack(val_losses).mean().item()
            print(f"{name:20s} step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}")
            with RESULTS.open("a", newline="") as f:
                csv.writer(f).writerow([name, step, train_loss, val_loss])
            losses = []
    return model, val_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="save the final weights (.pt)")
    args = parser.parse_args()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    chars, train_ids, val_ids = load_data()
    model = GPT(len(chars))
    params = sum(p.numel() for p in model.parameters())
    flops = count_flops(model, torch.zeros((1, CONTEXT), dtype=torch.long))
    print(f"{device}, vocab {len(chars)}, {params:,} parameters")
    print(f"{flops:,} forward FLOPs per sequence of {CONTEXT} tokens")

    val_rng = torch.Generator().manual_seed(SEED + 1)
    val_batches = [get_batch(val_ids, val_rng, device) for _ in range(EVAL_BATCHES)]

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, RESULTS.with_suffix(".py"))  # the code behind these numbers
    print(f"saving to {RESULTS}")
    with RESULTS.open("w", newline="") as f:
        csv.writer(f).writerow(["variant", "step", "train_loss", "val_loss"])

    final, weights = {}, {}
    for name in VARIANTS:
        model, final[name] = train(name, len(chars), train_ids, val_batches, device)
        weights[name] = {k: v.cpu() for k, v in model.state_dict().items()}

    first = next(iter(final))
    print(f"\nfinal val loss, and the difference from {first}")
    for name, val_loss in final.items():
        print(f"{name:20s} {val_loss:.4f}  {val_loss - final[first]:+.4f}")

    if args.save:
        torch.save(weights, RESULTS.with_suffix(".pt"))  # {variant: state dict}
        print(f"weights in {RESULTS.with_suffix('.pt')}")


if __name__ == "__main__":
    main()
