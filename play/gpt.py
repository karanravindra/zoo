"""Question: does this baseline learn, and what val loss should a variant beat?

A small char-level GPT on tiny Shakespeare, in plain PyTorch.
To try an idea, copy the file (cp play/gpt.py play/my_idea.py) and edit `Attention`.

Run: uv run play/gpt.py  (each run saves its losses and a copy of this file in
play/results/gpt/, named by start time; add --save to keep the weights as a .pt)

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
SAMPLE_CHARS = 500

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA = Path(__file__).parent / ".data" / "tinyshakespeare.txt"
RUN = time.strftime("%Y-%m-%d_%H-%M-%S")
RESULTS = Path(__file__).parent / "results" / Path(__file__).stem / f"{RUN}.csv"


class Attention(nn.Module):
    """Causal multi-head self-attention. This is the place to try things."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, attn_impl="fast"):  # (B, T, DIM)
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, HEADS, DIM // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (B, HEADS, T, DIM // HEADS)

        if attn_impl == "fast":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5  # (B, HEADS, T, T)
            future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, float("-inf"))  # no peeking ahead
            weights = scores.softmax(dim=-1)
            y = weights @ v  # (B, HEADS, T)

        return self.out(y.transpose(1, 2).reshape(B, T, DIM))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.RMSNorm(DIM)
        self.attn = Attention()
        self.mlp_norm = nn.RMSNorm(DIM)
        self.mlp = nn.Sequential(
            nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM)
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


@torch.no_grad()
def generate(model, idx, new_tokens):
    for _ in range(new_tokens):
        with torch.autocast(idx.device.type, dtype=torch.bfloat16):
            logits = model(idx[:, -CONTEXT:])[:, -1]  # positions stop at CONTEXT
        next_id = torch.multinomial(logits.float().softmax(dim=-1), 1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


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
    chars, train_ids, val_ids = load_data()
    model = GPT(len(chars))
    params = sum(p.numel() for p in model.parameters())
    flops = count_flops(model, torch.zeros((1, CONTEXT), dtype=torch.long))
    print(f"{device}, vocab {len(chars)}, {params:,} parameters")
    print(f"{flops:,} forward FLOPs per sequence of {CONTEXT} tokens")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # Batches have their own generators: a variant that draws more or fewer random
    # numbers at init still sees the same data, so val losses are comparable.
    train_rng = torch.Generator().manual_seed(SEED)
    val_rng = torch.Generator().manual_seed(SEED + 1)
    val_batches = [get_batch(val_ids, val_rng, device) for _ in range(EVAL_BATCHES)]

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, RESULTS.with_suffix(".py"))  # the code behind these numbers
    print(f"saving to {RESULTS}")
    with RESULTS.open("w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss"])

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
            print(f"step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}")
            with RESULTS.open("a", newline="") as f:
                csv.writer(f).writerow([step, train_loss, val_loss])
            losses = []

    if args.save:
        weights = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(weights, RESULTS.with_suffix(".pt"))
        print(f"weights in {RESULTS.with_suffix('.pt')}")

    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=device)  # id 0 is "\n"
    sample = generate(model, start, SAMPLE_CHARS)[0]
    print("".join(chars[i] for i in sample.tolist()))


if __name__ == "__main__":
    main()
