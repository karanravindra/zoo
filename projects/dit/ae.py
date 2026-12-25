"""Stage `ae`: a TiTok-style 1D tokenizer (Yu et al., "An Image is Worth 32 Tokens for Reconstruction and Generation"),
trained on AFHQv2 pixels with L1 + LPIPS and, optionally, a PatchGAN loss.

Encoder: patchify the image, add a position embedding, append `num_tokens` learned latent tokens, run a ViT and keep only the
latent tokens, each projected to `channels` numbers. `quantizer="none"` bounds them with tanh (continuous tokens, for a diffusion
model); `"fsq"` rounds each channel to a few levels (discrete tokens, finite scalar quantization with a straight-through gradient).
Decoder: the tokens are projected up and appended to one learned mask token per patch. A second ViT mixes them, then a spatial head
upsamples the mask-token features and mixes across patch boundaries before projecting to RGB.
With `num_reads > 0`, latents cross-attend to the same patch embeddings at intervals. The decoder writes codes to patch queries
once, then mixes the patches in its last block. The remaining self-attention blocks operate on latents only.

The latent is `num_tokens` x `channels` whatever the image size; only the patch grid grows with it. Position embeddings are one
learned `pos_grid` x `pos_grid` grid, resized (antialiased when it shrinks) to each image's patch grid, so a model trained at 256 px
reads and writes 512 px as is (and `--init` adapts it). Images live in [-1, 1] and the output is not clamped.
Parameter names are `encoder.{patch_embed, pos, latents, blocks.i, norm, proj}` and `decoder.{proj, latent_pos, mask, pos, blocks.j, norm, out}`.

The GAN is added without a second optimizer: the generator's term runs through the discriminator with its parameters detached, so
one backward pass trains the tokenizer on the generator terms and the discriminator on its own hinge loss.
"""

from __future__ import annotations

from typing import Literal

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

import mps_kernels as metal
from config import AEConfig
from mps_attention import attention as metal_attention
from pgn import PGNLoss

from rfid import FeatureStats, Inception, frechet_distance

from zoo.metrics import psnr, ssim
from zoo.training import JointOptimizer, compile_, log_images, make_scheduler, muon_class

IMAGE_CHANNELS = 3
GROUPS = 8  # GroupNorm groups in the discriminator
REF_GRID = 16  # RoPE coordinates span this range whatever the grid size, so a position keeps its place at any resolution


def make_norm(dim: int, rmsnorm: bool) -> nn.Module:
    return nn.RMSNorm(dim, eps=1e-6) if rmsnorm else nn.LayerNorm(dim)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(dim, hidden, bias=False), nn.Linear(dim, hidden, bias=False), nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rope_table(head_dim: int, h: int, w: int, extra: int, device, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each (h*w + extra, head_dim / 2): axial 2D angles for the h x w patch tokens (the first half of the angles turns with the
    row, the second with the column, at coordinates normalised to REF_GRID), and the identity for the `extra` tokens after them (the latents)."""
    quarter = head_dim // 4
    omega = 1.0 / theta ** (torch.arange(quarter, dtype=torch.float32, device=device) / quarter)
    ys = (torch.arange(h, device=device) + 0.5) * REF_GRID / h
    xs = (torch.arange(w, device=device) + 0.5) * REF_GRID / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    angle = torch.cat([yy.flatten()[:, None] * omega, xx.flatten()[:, None] * omega], dim=1)
    pad = torch.zeros(extra, angle.shape[1], device=device)
    angle = torch.cat([angle, pad])
    return angle.cos(), angle.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class MoE(nn.Module):
    """A mixture-of-experts MLP in the style of DeepSeekMoE: `shared` experts every token passes through (one SwiGLU `shared` experts wide, the same
    function as that many summed), plus `experts` routed SwiGLU experts of hidden size `hidden`.

    Two routings, both with static shapes (they compile, CUDA graphs included). `token`: a softmax router, each token uses its `top_k` best experts, weighted
    by their score (not renormalised). On CUDA with bf16 only the chosen experts are computed, by the Triton kernels of `zoo.gmm` (the same as `projects/gpt`'s);
    otherwise every expert is evaluated and the unchosen ones multiplied by zero, which costs the compute of all of them. `expert` (expert choice, Zhou et al. 2022): each expert takes its `top_k * n / experts` best-scoring tokens of
    each sequence, so only those are computed, the load is even by construction and nothing needs a balance loss; a token can be taken by none or by several."""

    routed = None  # `zoo.gmm.routed_mlp`, imported by the first MoE that can use it, so that a dense model never loads Triton

    def __init__(self, dim: int, hidden: int, experts: int, shared: int, top_k: int, routing: str, impl: str = "dense"):
        super().__init__()
        self.experts, self.top_k, self.routing, self.impl = experts, top_k, routing, impl
        if routing == "token" and impl in ("auto", "triton") and MoE.routed is None:
            try:
                from zoo.gmm import routed_mlp

                MoE.routed = staticmethod(routed_mlp)
            except ImportError:
                if impl == "triton":
                    raise
        self.gate = nn.Linear(dim, experts, bias=False)  # the router
        self.shared = SwiGLU(dim, shared * hidden) if shared else None
        self.w1 = nn.Parameter(torch.empty(experts, hidden, dim))  # gate
        self.w3 = nn.Parameter(torch.empty(experts, hidden, dim))  # up
        self.w2 = nn.Parameter(torch.empty(experts, dim, hidden))  # down
        for w in (self.w1, self.w3, self.w2):  # nn.Linear's default
            bound = w.shape[-1] ** -0.5
            nn.init.uniform_(w, -bound, bound)

    def uses_triton(self, x: torch.Tensor) -> bool:
        """Whether the routed experts run on the Triton kernels for activations like `x`: `triton` on CUDA with bf16 or fp16 (in training anything else is an error, in eval it falls back to the masked path), `auto` on CUDA with bf16."""
        if self.routing != "token" or self.impl == "dense":
            return False
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        if self.impl == "triton":
            ok = x.device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
            if not ok and self.training:  # training is where a silent fallback would hide a slow run; scoring, sampling and summaries may run anywhere, in fp32
                raise ValueError(f"--moe-impl triton needs CUDA and bf16 or fp16 (got {x.device.type}, {dtype})")
            return ok
        return MoE.routed is not None and x.device.type == "cuda" and dtype == torch.bfloat16

    def forward(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        b, n, d = x.shape
        scores = self.gate(x).float().softmax(-1)  # (b, n, experts)
        if self.routing == "token":
            weight, picked = scores.topk(self.top_k, dim=-1)
            if self.uses_triton(x):  # the (token, k) slots sorted by expert, no padding; the kernels gather, apply the chosen experts and combine
                dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
                slots = picked.reshape(-1)
                order = slots.argsort(stable=True)
                counts = torch.zeros(self.experts, dtype=torch.long, device=x.device).scatter_add_(0, slots, torch.ones_like(slots))
                back = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=x.device))  # where each slot went
                w1, w3, w2 = (w.to(dtype) for w in (self.w1, self.w3, self.w2))
                y = MoE.routed(x.reshape(-1, d).to(dtype), order, back, weight.reshape(-1), counts.cumsum(0).to(torch.int32), w1, w3, w2, self.top_k, dtype).view(b, n, d).to(x.dtype)
            else:
                gates = torch.zeros_like(scores).scatter(-1, picked, weight)
                h = F.silu(torch.einsum("bnd,ehd->bneh", x, self.w1)) * torch.einsum("bnd,ehd->bneh", x, self.w3)
                y = torch.einsum("bneh,edh->bnd", h * gates.unsqueeze(-1).to(h.dtype), self.w2).to(x.dtype)
            if stats is not None:  # the balance loss of each sequence (Switch / DeepSeekMoE eq. 12-14) averaged over the batch, and the load imbalance of the batch
                chosen = torch.zeros_like(scores).scatter(-1, picked, 1.0)
                f = chosen.mean(1) * (self.experts / self.top_k)  # 1 for an expert used as much as the average
                load = chosen.sum((0, 1)).detach()
                stats.append(((f * scores.mean(1)).sum(-1).mean(), (load.max() - load.mean()) / load.mean()))
        else:
            c = min(n, max(1, round(n * self.top_k / self.experts)))
            g, idx = scores.transpose(1, 2).topk(c, dim=-1)  # (b, experts, c): each expert's best tokens and their scores
            rows = (idx + torch.arange(b, device=x.device)[:, None, None] * n).transpose(0, 1).reshape(self.experts, b * c)  # their rows of x.view(b * n, d), expert-major
            xs = x.reshape(b * n, d)[rows]  # (experts, b * c, d): one batched matmul per projection, on cuBLAS
            h = F.silu(torch.bmm(xs, self.w1.transpose(1, 2))) * torch.bmm(xs, self.w3.transpose(1, 2))
            out = torch.bmm(h, self.w2.transpose(1, 2)) * g.transpose(0, 1).reshape(self.experts, b * c, 1).to(h.dtype)
            y = torch.zeros(b * n, d, dtype=x.dtype, device=x.device).index_add_(0, rows.reshape(-1), out.reshape(-1, d).to(x.dtype)).view(b, n, d)
        return y if self.shared is None else y + self.shared(x)


def make_moe(c: AEConfig, side: str, layer: int) -> MoE | None:
    """The experts of block `layer` of the encoder or decoder (`side`), or None for a dense block."""
    if not c.moe_experts or layer < c.moe_first_dense or c.moe_in not in ("both", side):
        return None
    mult = c.moe_expert_mult or 1 / (c.moe_shared + c.moe_top_k)
    hidden = max(32, int(c.width * c.mlp_ratio * 2 / 3 * mult / 32 + 0.5) * 32)  # SwiGLU hidden size that keeps the parameter count of the dense GELU MLP at mult = 1
    return MoE(c.width, hidden, c.moe_experts, c.moe_shared, c.moe_top_k, c.moe_routing, c.moe_impl)


def edge_loss(a: torch.Tensor, b: torch.Tensor, scales: int = 3) -> torch.Tensor:
    """L1 between the finite-difference image gradients of `a` and `b`, at `scales` resolutions (halved by average pooling)."""
    total = 0.0
    for _ in range(scales):
        total = total + (a[..., :, 1:] - a[..., :, :-1] - (b[..., :, 1:] - b[..., :, :-1])).abs().mean() \
                      + (a[..., 1:, :] - a[..., :-1, :] - (b[..., 1:, :] - b[..., :-1, :])).abs().mean()
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return total / scales


def luminance(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def radial_frequency(h: int, w: int, device) -> torch.Tensor:
    """The distance from the origin of each (rfft2) frequency of an h x w image, in cycles per pixel: 0.5 is the Nyquist frequency along an axis."""
    return (torch.fft.fftfreq(h, device=device)[:, None] ** 2 + torch.fft.rfftfreq(w, device=device)[None, :] ** 2).sqrt()


def fft_amp_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """L1 between the log amplitude spectra of the luminance of `a` and `b`, weighted up with the frequency (0 at DC, 1 at 0.5 cycles per pixel): it asks for the right amount of detail at each frequency
    and not for its exact phase, which a 2 kbit code cannot carry. Runs in float32 whatever the autocast."""
    with torch.autocast(a.device.type, enabled=False):
        fa, fb = (torch.fft.rfft2(luminance(t.float()), norm="ortho") for t in (a, b))
        weight = (radial_frequency(a.shape[-2], a.shape[-1], a.device) / 0.5).clamp(max=1.0)
        return ((torch.log1p(fa.abs()) - torch.log1p(fb.abs())).abs() * weight).mean()


def fft_window_amp_loss(a: torch.Tensor, b: torch.Tensor, window: int = 32, stride: int = 16) -> torch.Tensor:
    """`fft_amp_loss` per local window: the log amplitude spectra of the luminance in overlapping `window` x `window` tiles (Hann-tapered, every `stride` pixels) are compared and weighted up with the frequency, so each
    region of the image has to have the detail energy of that region of the target. The global version is satisfied by one fixed burst of noise anywhere (it adds amplitude at every frequency and the phase is free), which
    is what `amp` did (a speckle blob at the same patch in every image); here a burst helps only the tiles it falls in, and the other tiles still lack their energy."""
    with torch.autocast(a.device.type, enabled=False):
        taper = torch.hann_window(window, device=a.device, dtype=torch.float32)
        taper = taper[:, None] * taper[None, :]
        tiles = [F.unfold(luminance(t.float())[:, None], window, stride=stride).transpose(1, 2).reshape(-1, window, window) * taper for t in (a, b)]
        fa, fb = (torch.fft.rfft2(t, norm="ortho") for t in tiles)
        weight = (radial_frequency(window, window, a.device) / 0.5).clamp(max=1.0)
        return ((torch.log1p(fa.abs()) - torch.log1p(fb.abs())).abs() * weight).mean()


def fft_focal_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The focal frequency loss (Jiang et al., 2021) on the RGB complex spectra: the squared spectrum error, each frequency weighted by its own error (normalised per image channel, no gradient through the weight), so the
    frequencies the model gets most wrong count most. It asks for the phase too. About 4 times the cost of `fft_amp_loss`."""
    with torch.autocast(a.device.type, enabled=False):
        fa, fb = (torch.fft.fft2(t.float(), norm="ortho") for t in (a, b))
        err = (fa - fb).abs() ** 2
        weight = err.sqrt().detach()
        weight = weight / weight.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        return (weight * err).mean()


def laplacian_loss(a: torch.Tensor, b: torch.Tensor, levels: int = 4) -> torch.Tensor:
    """L1 between the Laplacian pyramid bands of `a` and `b` (each band is an image minus its blurred, halved and upsampled self; band 0 is the finest, periods of 2 to 4 px), each band weighted by 2 for every
    level finer than the coarsest: 8, 4, 2, 1 with 4 levels. The same idea as the spectrum losses in pixel space, with a band per octave, so it constrains where the detail is (phase) too."""
    total = 0.0
    for i in range(levels):
        la, lb = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        total = total + 2.0 ** (levels - 1 - i) * ((a - F.interpolate(la, scale_factor=2)) - (b - F.interpolate(lb, scale_factor=2))).abs().mean()
        a, b = la, lb
    return total


FREQ_LOSSES = {"amp": fft_amp_loss, "wamp": fft_window_amp_loss, "lap": laplacian_loss, "focal": fft_focal_loss}


def hf_power(recon: torch.Tensor, target: torch.Tensor, cutoff: float = 0.125) -> torch.Tensor:
    """The power of the luminance above `cutoff` cycles per pixel (periods under 8 px) in `recon`, over that of `target`: 1 = as much fine detail as the image, below 1 = smoother (an L1 optimum
    averages what it cannot predict). Over the whole batch."""
    with torch.autocast(recon.device.type, enabled=False):
        fr, ft = (torch.fft.rfft2(luminance(t.float()), norm="ortho") for t in (recon, target))
        high = radial_frequency(recon.shape[-2], recon.shape[-1], recon.device) >= cutoff
        return (fr.abs() ** 2)[:, high].sum() / (ft.abs() ** 2)[:, high].sum().clamp_min(1e-12)


class Bottleneck(nn.Module):
    """Tokens (..., C) before the bottleneck -> tokens in [-1, 1]. `fsq` snaps each channel to one of `levels[i]` values."""

    def __init__(self, kind: str, levels: tuple[int, ...], mps_kernels: str = "off"):
        super().__init__()
        self.kind = kind
        self.mps_kernels = mps_kernels
        if kind == "fsq":
            lv = torch.tensor(levels)
            self.register_buffer("levels", lv, persistent=False)  # follow from the config, so the state dict stays free of them
            self.register_buffer("half_width", lv // 2, persistent=False)
            self.register_buffer("basis", torch.cumprod(torch.tensor([1, *levels[:-1]]), 0), persistent=False)
            if mps_kernels != "off":
                # The FSQ bounds are constant. Avoid dispatching small operations every batch.
                half, offset, shift = self._bounds()
                self.register_buffer("bound", half, persistent=False)
                self.register_buffer("offset", offset, persistent=False)
                self.register_buffer("shift", shift, persistent=False)

    def _bounds(self):
        half = (self.levels - 1) * (1 - 1e-3) / 2
        offset = (self.levels % 2 == 0).float() * 0.5
        return half, offset, (offset / half).atanh()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float()
        if self.kind == "none":
            return z.tanh()
        if metal.enabled(self.mps_kernels, z) and self.bound.dtype == torch.float32:
            half, offset, shift = self.bound, self.offset, self.shift
        else:
            half, offset, shift = self._bounds()
        z = (z + shift).tanh() * half - offset
        return (z + (z.round() - z).detach()) / self.half_width

    def to_indices(self, q: torch.Tensor) -> torch.Tensor:
        digits = (q * self.half_width + self.half_width).round().long()
        return (digits * self.basis).sum(-1)


def add_norm(x: torch.Tensor, layer: nn.Module, branch: torch.Tensor | None = None, fast: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual stream with `branch` added, and its norm (one fused Metal kernel when `fast`)."""
    if fast:
        return metal.norm(x, layer, branch)
    x = x if branch is None else x + branch
    return x, layer(x)


class Block(nn.Module):
    """Pre-norm self- or cross-attention. Only the spatial side of a read/write gets RoPE."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, swiglu: bool = False, rmsnorm: bool = False, moe: MoE | None = None,
                 cross: Literal["read", "write"] | None = None, attn_impl: str = "sdpa", mps_kernels: str = "off"):
        super().__init__()
        self.heads = heads
        self.norm1 = make_norm(dim, rmsnorm)
        self.cross = cross
        self.attn_impl = attn_impl
        self.mps_kernels = mps_kernels
        if cross:
            self.q = nn.Linear(dim, dim)
            self.kv = nn.Linear(dim, 2 * dim)
            self.memory_norm = make_norm(dim, rmsnorm)
        else:
            self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = make_norm(dim, rmsnorm)
        if moe is not None:
            self.mlp = moe
        elif swiglu:  # the hidden size that keeps the parameter count of the GELU MLP (2/3 of its width), a multiple of 32
            self.mlp = SwiGLU(dim, int(dim * mlp_ratio * 2 / 3 / 32 + 0.5) * 32)
        else:
            self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None, stats: list | None = None,
                memory: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        fast = metal.enabled(self.mps_kernels, x)
        _, h = add_norm(x, self.norm1, fast=fast)
        if self.cross:
            assert memory is not None
            q = self.q(h).view(b, n, self.heads, c // self.heads).transpose(1, 2)
            _, mem = add_norm(memory, self.memory_norm, fast=fast)
            k, v = self.kv(mem).view(b, -1, 2, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        else:
            q, k, v = self.qkv(h).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        if rope is not None:
            rotate = metal.rotate if fast and q.dtype == torch.bfloat16 and q.size(-1) == 64 else apply_rope
            if self.cross != "read":
                q = rotate(q, *rope)
            if self.cross != "write":
                k = rotate(k, *rope)
        attend = metal_attention if self.attn_impl == "metal" else F.scaled_dot_product_attention
        branch = self.proj(attend(q, k, v).transpose(1, 2).reshape(b, n, c))
        x, h = add_norm(x, self.norm2, branch, fast)
        if fast and isinstance(self.mlp, SwiGLU):
            return x + metal.swiglu(h, self.mlp)
        return x + (self.mlp(h, stats) if isinstance(self.mlp, MoE) else self.mlp(h))


def patch_grid(size, patch_size: int) -> tuple[int, int]:
    h, w = size
    if h % patch_size or w % patch_size:
        raise ValueError(f"image size {h}x{w} must be a multiple of the patch size {patch_size}")
    return h // patch_size, w // patch_size


def grid_tokens(grid: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The learned (1, C, G, G) position grid resized to h x w patches, as (1, h*w, C)."""
    if tuple(grid.shape[-2:]) != (h, w):
        grid = F.interpolate(grid, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
    return grid.flatten(2).transpose(1, 2)


def _embedding(*shape: int) -> nn.Parameter:
    return nn.Parameter(nn.init.trunc_normal_(torch.empty(*shape), std=0.02))


class Encoder(nn.Module):
    def __init__(self, c: AEConfig, channels: int):
        super().__init__()
        self.patch_size, self.num_tokens, self.rope, self.head_dim = c.patch_size, c.num_tokens, c.rope, c.width // c.heads
        self.patch_embed = nn.Conv2d(IMAGE_CHANNELS, c.width, c.patch_size, stride=c.patch_size)
        self.pos = _embedding(1, c.width, c.pos_grid, c.pos_grid)
        self.latents = _embedding(1, c.num_tokens, c.width)
        self.registers = _embedding(1, c.enc_registers, c.width) if c.enc_registers else None  # absent at 0, so older checkpoints load as they are
        reads = {i * c.depth // c.num_reads for i in range(c.num_reads)}
        self.blocks = nn.ModuleList(
            Block(c.width, c.heads, c.mlp_ratio, c.swiglu, c.rmsnorm, make_moe(c, "encoder", j),
                  "read" if j in reads else None, c.attn_impl, c.mps_kernels)
            for j in range(c.depth)
        )
        self.cross = bool(c.num_reads)
        self.norm = make_norm(c.width, c.rmsnorm)
        self.proj = nn.Linear(c.width, channels)

    def forward(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        h, w = patch_grid(x.shape[-2:], self.patch_size)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2) + grid_tokens(self.pos, h, w)
        t = self.latents.expand(len(x), -1, -1)
        if self.registers is not None:
            t = torch.cat([t, self.registers.expand(len(x), -1, -1)], dim=1)
        rope = rope_table(self.head_dim, h, w, 0 if self.cross else t.shape[1], t.device) if self.rope else None  # latents and registers are not rotated
        if not self.cross:
            t = torch.cat([patches, t], dim=1)
        for block in self.blocks:
            spatial = block.cross or not self.cross  # latent-only blocks have no positions to rotate
            t = block(t, rope if spatial else None, stats, memory=patches)
        start = 0 if self.cross else h * w
        return self.proj(self.norm(t[:, start : start + self.num_tokens]))  # the latent slots (B, K, channels), before the bottleneck; the registers' outputs are dropped


def refined(img: torch.Tensor, head: nn.Sequential, impl: str, training: bool) -> torch.Tensor:
    """`img + head(img)` by `impl`: `cudnn` the layers as they are; `triton` the fused kernels of `refine.py` (an error in training where they cannot run: scoring and sampling run in fp32 and fall back); `auto` the kernels
    where they can run. `refine` imports Triton, so it is imported only for a bf16 or fp16 CUDA image."""
    if impl != "cudnn" and img.is_cuda and img.dtype in (torch.bfloat16, torch.float16):
        import refine

        if refine.usable(img, head):
            return refine.refine_triton(img, head)
    if impl == "triton" and training:
        raise ValueError(f"--refine-impl triton needs a bf16 or fp16 CUDA image and a refine width of 16, 32 or 64 (got {img.dtype} on {img.device.type})")
    return img + head(img)


def spatial_head(dim: int, width: int, patch_size: int) -> nn.Sequential:
    """Turn the patch feature grid into RGB with learned 2x upsampling stages."""
    layers: list[nn.Module] = [nn.Conv2d(dim, width, 1), nn.SiLU()]
    scale = patch_size
    while scale % 2 == 0:
        # Learn distinct features at each subpixel while mixing neighboring positions at the current scale.
        layers += [nn.Conv2d(width, 4 * width, 3, padding=1), nn.PixelShuffle(2), nn.SiLU()]
        scale //= 2
    if scale > 1:  # handle patch sizes that aren't powers of two
        layers.append(nn.Upsample(scale_factor=scale, mode="nearest"))
    layers.append(nn.Conv2d(width, IMAGE_CHANNELS, 3, padding=1))
    return nn.Sequential(*layers)


class Decoder(nn.Module):
    def __init__(self, c: AEConfig, channels: int):
        super().__init__()
        self.patch_size, self.num_tokens, self.rope, self.head_dim = c.patch_size, c.num_tokens, c.rope, c.width // c.heads
        self.proj = nn.Linear(channels, c.width)
        self.latent_pos = _embedding(1, c.num_tokens, c.width)
        self.mask = _embedding(1, 1, c.width)
        self.registers = _embedding(1, c.dec_registers, c.width) if c.dec_registers else None
        self.pos = _embedding(1, c.width, c.pos_grid, c.pos_grid)
        self.cross = bool(c.num_reads)
        self.blocks = nn.ModuleList(
            Block(c.width, c.heads, c.mlp_ratio, c.swiglu, c.rmsnorm, make_moe(c, "decoder", j),
                  "write" if self.cross and j == c.depth - 2 else None, c.attn_impl, c.mps_kernels)
            for j in range(c.depth)
        )
        self.norm = make_norm(c.width, c.rmsnorm)
        self.spatial_width = c.spatial_width
        self.mps_kernels = c.mps_kernels
        self.out = (
            spatial_head(c.width, c.spatial_width, c.patch_size)
            if c.spatial_width
            else nn.Linear(c.width, IMAGE_CHANNELS * c.patch_size**2)
        )
        self.refine, self.refine_impl = None, c.refine_impl
        if c.refine_width > 0:  # convolutions across the patch boundaries; the last one starts at zero, so the head starts as the identity
            w, n = c.refine_width, max(2, c.refine_layers)
            layers: list[nn.Module] = [nn.Conv2d(IMAGE_CHANNELS, w, 3, padding=1), nn.SiLU()]
            for _ in range(n - 2):
                layers += [nn.Conv2d(w, w, 3, padding=1), nn.SiLU()]
            last = nn.Conv2d(w, IMAGE_CHANNELS, 3, padding=1)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.refine = nn.Sequential(*layers, last)

    def forward(self, z: torch.Tensor, size, stats: list | None = None) -> torch.Tensor:
        h, w = patch_grid(size, self.patch_size)
        patches = (self.mask + grid_tokens(self.pos, h, w)).expand(len(z), -1, -1)  # one mask token per patch
        t = self.proj(z.to(self.proj.weight.dtype)) + self.latent_pos
        if self.registers is not None:
            t = torch.cat([t, self.registers.expand(len(z), -1, -1)], dim=1)
        rope = rope_table(self.head_dim, h, w, 0 if self.cross else t.shape[1], t.device) if self.rope else None  # latents and registers are not rotated
        if not self.cross:
            t = torch.cat([patches, t], dim=1)
        spatial = not self.cross
        for block in self.blocks:
            if block.cross:
                t = block(patches, rope, stats, memory=t)
                spatial = True
            else:
                t = block(t, rope if spatial else None, stats)
        patches = self.norm(t[:, : h * w])
        fast = metal.enabled(self.mps_kernels, patches)
        if self.spatial_width:
            grid = patches.reshape(len(z), h, w, -1).permute(0, 3, 1, 2)
            img = metal.spatial(grid, self.out, self.mps_kernels) if fast else self.out(grid)
        else:
            rgb = self.out(patches).transpose(1, 2).reshape(len(z), -1, h, w)
            img = F.pixel_shuffle(rgb, self.patch_size)
        if self.refine is None:
            return img
        if fast and self.refine_impl == "auto":
            return metal.refine(img, self.refine, self.mps_kernels)
        return refined(img, self.refine, self.refine_impl, self.training)


class TiTok(nn.Module):
    def __init__(self, c: AEConfig):
        super().__init__()
        if c.num_reads < 0 or c.num_reads > c.depth or (c.num_reads and c.depth < 2):
            raise ValueError("--num-reads must be between 0 and --depth; cross-attention needs --depth >= 2")
        if c.patch_size < 1 or c.spatial_width < 0:
            raise ValueError("--patch-size must be positive and --spatial-width cannot be negative")
        if c.enc_registers < 0 or c.dec_registers < 0:
            raise ValueError(f"--enc-registers and --dec-registers cannot be negative, got {c.enc_registers} and {c.dec_registers}")
        if c.rope and (c.width // c.heads) % 4:
            raise ValueError(f"--rope needs a head dim (width / heads = {c.width // c.heads}) divisible by 4")
        if c.moe_experts:
            if not 1 <= c.moe_top_k <= c.moe_experts:
                raise ValueError(f"--moe-top-k must be between 1 and --moe-experts ({c.moe_experts}), got {c.moe_top_k}")
            if c.moe_shared < 0 or c.moe_aux < 0 or c.moe_expert_mult < 0 or not 0 <= c.moe_first_dense < c.depth:
                raise ValueError("--moe-shared, --moe-aux and --moe-expert-mult cannot be negative, and --moe-first-dense must be below --depth")
        self.channels = len(c.levels) if c.quantizer == "fsq" else c.latent_dim
        self.encoder = Encoder(c, self.channels)
        self.bottleneck = Bottleneck(c.quantizer, tuple(c.levels), c.mps_kernels)
        self.decoder = Decoder(c, self.channels)

    def encode(self, x: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        """Images (B, 3, H, W) -> tokens (B, K, channels) in [-1, 1]."""
        return self.bottleneck(self.encoder(x, stats))

    def decode(self, z: torch.Tensor, size, stats: list | None = None) -> torch.Tensor:
        """Tokens -> images of `size` = (H, W), which need not be the size they were encoded from."""
        return self.decoder(z, size, stats)

    def forward(self, x: torch.Tensor, moe_stats: bool = False):
        """The reconstruction; with `moe_stats` (token-routed experts, in training) `(reconstruction, balance loss, load imbalance)`, each averaged over the MoE layers."""
        stats: list | None = [] if moe_stats else None
        recon = self.decode(self.encode(x, stats), x.shape[-2:], stats)
        if not moe_stats:
            return recon
        return recon, torch.stack([s[0] for s in stats]).mean(), torch.stack([s[1] for s in stats]).mean()


class PatchDiscriminator(nn.Module):
    """PatchGAN: 4x4 convs (three stride 2, then stride 1) with GroupNorm and LeakyReLU, one logit per patch."""

    def __init__(self, width: int = 64):
        super().__init__()
        if width % GROUPS:
            raise ValueError(f"disc_width must be a multiple of {GROUPS}, got {width}")
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, w, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(w, 2 * w, 4, 2, 1), nn.GroupNorm(GROUPS, 2 * w), nn.LeakyReLU(0.2),
            nn.Conv2d(2 * w, 4 * w, 4, 2, 1), nn.GroupNorm(GROUPS, 4 * w), nn.LeakyReLU(0.2),
            nn.Conv2d(4 * w, 8 * w, 4, 1, 1), nn.GroupNorm(GROUPS, 8 * w), nn.LeakyReLU(0.2),
            nn.Conv2d(8 * w, 1, 4, 1, 1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def trainable_prefixes(selectors: list[str], depth: int, edge_blocks: int = 2) -> list[str]:
    """Selectors -> parameter-name prefixes: `all`; `middle` (the last encoder blocks, encoder.norm/proj, decoder.proj/pos and the
    first decoder blocks: what sits next to the latent); `decoder-head` (the last decoder blocks, norm, out and the refine head if there is one); or a literal prefix."""
    d = max(0, min(edge_blocks, depth))
    presets = {
        "all": [""],
        "middle": [*(f"encoder.blocks.{i}" for i in range(depth - d, depth)), "encoder.norm", "encoder.proj", "decoder.proj", "decoder.pos",
                   *(f"decoder.blocks.{j}" for j in range(d))],
        "decoder-head": [*(f"decoder.blocks.{j}" for j in range(depth - d, depth)), "decoder.norm", "decoder.out", "decoder.refine"],
    }  # fmt: skip
    return [p for s in selectors for p in presets.get(s, [s])]


def set_trainable(model: nn.Module, selectors: list[str], depth: int) -> None:
    """Freeze every parameter outside the selection. A prefix that matches nothing raises, so a typo cannot freeze everything."""
    prefixes = trainable_prefixes(selectors, depth)
    names = [n for n, _ in model.named_parameters()]
    hit = lambda name, p: p == "" or name == p or name.startswith(p + ".")  # noqa: E731
    for p in prefixes:
        if p != "decoder.refine" and not any(hit(n, p) for n in names):  # the refine head is optional: no head, nothing to train
            raise ValueError(f"--train {p!r} matches no parameter; names look like {sorted({'.'.join(n.split('.')[:2]) for n in names})[:8]}")
    for n, param in model.named_parameters():
        param.requires_grad_(any(hit(n, p) for p in prefixes))


def build_lpips(net: str, device) -> nn.Module:
    """The frozen LPIPS network `net` (vgg, alex or squeeze) in eval mode on `device`; its torchvision weights download on first use."""
    import warnings

    import lpips

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # lpips calls torchvision with the deprecated `pretrained` argument
        model = lpips.LPIPS(net=net, verbose=False)
    return model.to(device).eval().requires_grad_(False)


def param_groups(net: nn.Module, weight_decay: float, skip: set[int] = frozenset()) -> list[dict]:
    """The AdamW groups of the tokenizer, without the parameters in `skip` (ids; the Muon matrices): the matrices decay, everything else does not. A matrix is a 2D weight or an expert's (experts, out, in) tensor;
    the position embeddings and latents are 3D too, but are not matrices."""
    params = [p for p in net.parameters() if p.requires_grad and id(p) not in skip]
    experts = {id(p) for m in net.modules() if isinstance(m, MoE) for p in (m.w1, m.w3, m.w2)}
    decay = [p for p in params if p.ndim == 2 or id(p) in experts]
    plain = [p for p in params if not any(p is q for q in decay)]
    return [g for g in ({"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}) if g["params"]]


def muon_matrices(net: nn.Module) -> list[nn.Parameter]:
    """What `--optimizer muon` gives to Muon (torch's takes 2D matrices only): the 2D weights of the transformer blocks, encoder and decoder. Not the embeddings, latents, norms, biases, refine convolutions and
    output layers (AdamW), nor an MoE router (a (experts, width) matrix: orthogonalising two rows means nothing) and the experts' 3D tensors."""
    return [p for n, p in net.named_parameters() if p.requires_grad and p.ndim == 2 and n.startswith(("encoder.blocks.", "decoder.blocks.")) and ".mlp.gate." not in n]


def build_optimizer(net: nn.Module, c: AEConfig, extra: list[nn.Parameter] = ()) -> torch.optim.Optimizer:
    """AdamW (betas 0.9, 0.99) on the groups of `param_groups`, or with `--optimizer muon` Muon on `muon_matrices` and AdamW on the rest, behind one `JointOptimizer`. `extra` (the discriminator, the perceptual gradient network) trains with AdamW, undecayed."""
    muon = muon_matrices(net) if c.optimizer == "muon" else []
    groups = param_groups(net, c.weight_decay, {id(p) for p in muon})
    if extra:
        groups.append({"params": list(extra), "weight_decay": 0.0})
    adamw = torch.optim.AdamW(groups, lr=c.lr, betas=(0.9, 0.99))
    if not muon:
        return adamw
    muon_cls, impl = muon_class(c.muon_impl)
    if impl == "batched" and metal.enabled(c.mps_kernels, muon[0]):
        muon_cls, impl = metal.MetalMuon, "metal"
    matrices = muon_cls(muon, lr=c.muon_lr or c.lr, weight_decay=c.weight_decay, momentum=c.muon_momentum, adjust_lr_fn="match_rms_adamw")
    print(f"Muon ({impl}): {sum(p.numel() for p in muon) / 1e6:.2f}M parameters in {len(muon)} matrices; AdamW: {sum(p.numel() for g in groups for p in g['params']) / 1e6:.2f}M")
    return JointOptimizer([matrices, adamw])


class LitAE(L.LightningModule):
    """Built from the config as a plain dict, so `load_from_checkpoint` rebuilds it. `encode` / `decode` are what the DiT stage will call."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = c = AEConfig.from_dict(cfg)
        if c.fft_weight < 0:
            raise ValueError(f"--fft-weight cannot be negative, got {c.fft_weight}")
        if c.pgn_every < 0 or c.pgn_warmup < 0:
            raise ValueError("--pgn-every and --pgn-warmup cannot be negative")
        if c.pgn_every and (c.lpips_net == "none" or c.lpips_weight <= 0):
            raise ValueError("--pgn-every replaces the LPIPS loss, so it needs --lpips-net (vgg, alex or squeeze) and --lpips-weight > 0")
        self.net = TiTok(c)
        self.pgn = PGNLoss(c.pgn_width) if c.pgn_every else None  # the perceptual gradient network: trained with the tokenizer, on the true gradients of the steps that compute them
        self.disc = PatchDiscriminator(c.disc_width) if c.gan_weight > 0 else None
        self._lpips: list = []  # not a submodule: its weights belong neither to the checkpoint nor to the EMA
        self._inception: list = []  # likewise
        self._train_fns: dict = {}  # the training step's compiled losses, built on first use (a dict, so the compiled wrappers are not submodules either)
        self.preview: torch.Tensor | None = None
        set_trainable(self.net, c.train, c.depth)

    def setup(self, stage: str) -> None:
        if stage != "fit":
            return
        c = self.cfg
        if c.compile and c.mps_kernels != "off" and self.device.type == "mps":
            raise ValueError("--mps-kernels auto/fused needs --no-compile on MPS")
        if c.init:  # at fit time only, so loading a checkpoint for evaluation does not need the file it was started from
            state = torch.load(c.init, map_location="cpu", weights_only=False)["state_dict"]
            loaded = {k.removeprefix("net."): v for k, v in state.items() if k.startswith("net.")}
            mine = self.net.state_dict()
            usable = {k: v for k, v in loaded.items() if k in mine and mine[k].shape == v.shape}  # a flag added since (refine head, swiglu...) leaves its layers fresh
            self.net.load_state_dict({**mine, **usable})
            print(f"Network weights from {c.init}: {len(usable)} of {len(mine)} tensors loaded, {len(mine) - len(usable)} left at their initial values, {len(loaded) - len(usable)} of the checkpoint's not used")
        if c.compile:
            compile_(self.net)

    # --- tokens ----------------------------------------------------------------

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.encode(x)

    def decode(self, z: torch.Tensor, size) -> torch.Tensor:
        return self.net.decode(z, size)

    # --- losses ----------------------------------------------------------------

    def lpips(self):
        if not self._lpips:
            self._lpips.append(build_lpips(self.cfg.lpips_net, self.device))
        return self._lpips[0]

    def train_loss_fns(self) -> tuple:
        """`(lpips, edge)` as the training step calls them: compiled once with `compile` and `compile_loss` (the loader drops the last partial batch, so the shape is fixed; evaluation keeps the eager versions, whose last batch is another size)."""
        if not self._train_fns:
            wrap = (lambda f: torch.compile(f, dynamic=False)) if self.cfg.compile and self.cfg.compile_loss else (lambda f: f)
            self._train_fns["lpips"] = wrap(self.lpips()) if self.cfg.lpips_weight > 0 and self.cfg.lpips_net != "none" else None
            self._train_fns["edge"] = wrap(edge_loss)
            self._train_fns["pgn"] = wrap(self.pgn.student) if self.pgn is not None else None
            self._train_fns["freq"] = wrap(FREQ_LOSSES[self.cfg.fft_mode]) if self.cfg.fft_weight > 0 else None
        return self._train_fns["lpips"], self._train_fns["edge"]

    def train_freq_fn(self):
        """The compiled (with `compile_loss`) frequency loss of `--fft-mode`, or None when `--fft-weight` is 0."""
        self.train_loss_fns()
        return self._train_fns["freq"]

    def training_step(self, batch, batch_idx):
        c = self.cfg
        x = batch.float() / 127.5 - 1
        if c.flip:
            x = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(-1), x)
        routed = bool(c.moe_experts) and c.moe_routing == "token"  # only token routing has a router to balance
        if routed:
            recon, balance, imbalance = self.net(x, moe_stats=True)
        else:
            recon = self.net(x)
        if metal.enabled(c.mps_kernels, recon):
            l1 = metal.l1(recon, x)  # reads the bf16 output directly
            recon = recon.float()
        else:
            recon = recon.float()
            l1 = F.l1_loss(recon, x)
        loss = c.l1_weight * l1
        logs = {"train/l1": l1}
        if routed:
            loss = loss + c.moe_aux * balance  # trains the routers; the logged train/l1 and val/loss stay reconstruction only
            logs |= {"train/moe_balance": balance, "train/moe_imbalance": imbalance}  # 1 = every expert gets its share; imbalance 0 = even
        lpips_fn, edge_fn = self.train_loss_fns()
        if lpips_fn is not None and self.pgn is not None:
            refresh = self.global_step < c.pgn_warmup or self.global_step % c.pgn_every == 0 or self.pgn.cos_ema < c.pgn_min_cos  # the last: a student that does not follow the gradient is not used
            term, student_loss, pgn_logs = self.pgn.term(lpips_fn, recon, x, c.lpips_weight, refresh, self._train_fns["pgn"], c.pgn_chunk)
            loss = loss + term + student_loss  # the term's gradient reaches the tokenizer, the student loss only the student (its inputs are detached)
            logs |= pgn_logs | {"pgn/true_step": torch.tensor(float(refresh), device=recon.device)}  # measured on the refresh steps, repeated on the others so that every step logs the same keys
        elif lpips_fn is not None:
            lp = lpips_fn(recon, x).mean()
            loss = loss + c.lpips_weight * lp
            logs["train/lpips"] = lp
        if c.edge_weight > 0:
            edge = edge_fn(recon, x)
            loss = loss + c.edge_weight * edge
            logs["train/edge"] = edge
        freq_fn = self.train_freq_fn()
        if freq_fn is not None:
            freq = freq_fn(recon, x)
            loss = loss + c.fft_weight * freq
            logs["train/fft"] = freq
        if self.disc is not None and self.global_step >= c.gan_start:
            frozen = {k: v.detach() for k, v in self.disc.named_parameters()}
            g_adv = -functional_call(self.disc, frozen, (recon,)).mean()  # the tokenizer's term: no gradient reaches the discriminator
            d_loss = F.relu(1 - self.disc(x)).mean() + F.relu(1 + self.disc(recon.detach())).mean()
            loss = loss + c.gan_weight * g_adv + d_loss
            logs |= {"train/g_adv": g_adv, "train/d_loss": d_loss}
        logs["train/loss"] = loss
        self.log_dict(logs, on_step=True, on_epoch=False, batch_size=len(x))
        return loss

    def _eval_step(self, batch, batch_idx: int, prefix: str) -> None:
        x = batch.float() / 127.5 - 1
        recon = self.net(x).float().clamp(-1, 1)
        l1 = F.l1_loss(recon, x)
        logs = {f"{prefix}/l1": l1, f"{prefix}/psnr": psnr(recon, x).mean(), f"{prefix}/ssim": ssim(recon, x).mean(), f"{prefix}/edge": edge_loss(recon, x), f"{prefix}/hf_power": hf_power(recon, x)}
        loss = self.cfg.l1_weight * l1  # the reconstruction terms only: the same number with or without the GAN
        if self.cfg.lpips_net != "none":
            lp = torch.cat([self.lpips()(r, t) for r, t in zip(recon.split(32), x.split(32))]).mean()  # 32 images at a time: VGG on 128 at 256 px does not fit beside the training state
            logs[f"{prefix}/lpips"] = lp
            loss = loss + self.cfg.lpips_weight * lp
        self.log_dict(logs | {f"{prefix}/loss": loss}, on_epoch=True, batch_size=len(x))
        if batch_idx == 0:
            self.preview = torch.cat([x[:8], recon[:8]])

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch, batch_idx, "val")

    def inception(self):
        if not self._inception:
            self._inception.append(Inception(self.device))
        return self._inception[0]

    def on_test_epoch_start(self) -> None:
        self.real_stats, self.fake_stats = FeatureStats(self.device), FeatureStats(self.device)

    def test_step(self, batch, batch_idx):
        self._eval_step(batch, batch_idx, "test")
        x = batch.float() / 127.5 - 1  # the same images and reconstructions again for the Inception statistics (rFID)
        with torch.no_grad():
            recon = self.net(x).float()
            self.real_stats.update(self.inception()(x))
            self.fake_stats.update(self.inception()(recon))

    def on_validation_epoch_end(self) -> None:
        if not self.trainer.sanity_checking and self.preview is not None:
            log_images(self.trainer, "val/recon", self.preview, nrow=8)  # top row: images, bottom row: reconstructions

    def on_test_epoch_end(self) -> None:
        self.log("test/rfid", frechet_distance(self.real_stats, self.fake_stats))  # over the test split only (1,467 images): compare runs, not published numbers
        if self.preview is not None:
            log_images(self.trainer, "test/recon", self.preview, nrow=8)

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        """With a GAN, clip the tokenizer's and the discriminator's gradients separately and log both norms (before clipping): one
        joint clip would let the discriminator's large, erratic gradients shrink the tokenizer's update, and hide which of the two is large."""
        if self.disc is None and self.pgn is None:
            return self.clip_gradients(optimizer, gradient_clip_val=gradient_clip_val, gradient_clip_algorithm=gradient_clip_algorithm)
        clip = gradient_clip_val or float("inf")
        g = torch.nn.utils.clip_grad_norm_([p for p in self.net.parameters() if p.requires_grad], clip)
        logs = {"stats/grad_norm_g": g}
        if self.disc is not None:
            logs["stats/grad_norm_d"] = torch.nn.utils.clip_grad_norm_(self.disc.parameters(), clip)
        if self.pgn is not None:
            logs["stats/grad_norm_pgn"] = torch.nn.utils.clip_grad_norm_(self.pgn.parameters(), clip)
        self.log_dict(logs, on_step=True, on_epoch=False)

    def configure_optimizers(self):
        c = self.cfg
        extra = (list(self.disc.parameters()) if self.disc is not None else []) + (list(self.pgn.parameters()) if self.pgn is not None else [])
        opt = build_optimizer(self.net, c, extra)
        return {"optimizer": opt, "lr_scheduler": make_scheduler(opt, c, int(self.trainer.estimated_stepping_batches))}
