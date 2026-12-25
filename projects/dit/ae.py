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

This file is the network's skeleton and the training loop. Each option has its own module: `layers/` (mixture of experts, bottleneck, positions, the refine head's dispatch), `kernels/` (Metal and Triton),
`optim/tokenizer.py` (Muon, `--train`), `evals/rfid.py`, and `zoo.nn.image` (losses, LPIPS, the perceptual gradient network, the PatchGAN, the decoder heads). Which settings go together is checked in `config.py`.

The GAN is added without a second optimizer: the generator's term runs through the discriminator with its parameters detached, so
one backward pass trains the tokenizer on the generator terms and the discriminator on its own hinge loss.
"""

from __future__ import annotations

from typing import Literal

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import AEConfig, check_ae, check_device
from evals.rfid import FeatureStats, Inception, frechet_distance
from kernels import titok as metal
from layers.bottleneck import Bottleneck
from layers.heads import refined
from layers.moe import MoE, make_moe
from layers.position import apply_rope, grid_tokens, rope_table
from optim.tokenizer import build_optimizer, set_trainable

from zoo.kernels.mps import attention as metal_attention
from zoo.metrics import psnr, ssim
from zoo.nn.image import FREQ_LOSSES, PatchDiscriminator, PGNLoss, build_lpips, edge_loss, hf_power, hinge_gan_losses, refine_head, spatial_head
from zoo.nn.mlp import SwiGLU
from zoo.training import compile_, log_images, make_scheduler

IMAGE_CHANNELS = 3


def make_norm(dim: int, rmsnorm: bool) -> nn.Module:
    return nn.RMSNorm(dim, eps=1e-6) if rmsnorm else nn.LayerNorm(dim)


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
        _, h = metal.add_norm(x, self.norm1, fast=fast)
        if self.cross:
            assert memory is not None
            q = self.q(h).view(b, n, self.heads, c // self.heads).transpose(1, 2)
            _, mem = metal.add_norm(memory, self.memory_norm, fast=fast)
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
        x, h = metal.add_norm(x, self.norm2, branch, fast)
        if fast and isinstance(self.mlp, SwiGLU):
            return x + metal.swiglu(h, self.mlp)
        return x + (self.mlp(h, stats) if isinstance(self.mlp, MoE) else self.mlp(h))


def patch_grid(size, patch_size: int) -> tuple[int, int]:
    h, w = size
    if h % patch_size or w % patch_size:
        raise ValueError(f"image size {h}x{w} must be a multiple of the patch size {patch_size}")
    return h // patch_size, w // patch_size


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
        if c.refine_width > 0:  # convolutions across the patch boundaries; the head starts as the identity
            self.refine = refine_head(c.refine_width, c.refine_layers, IMAGE_CHANNELS)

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
        check_ae(c)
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


class LitAE(L.LightningModule):
    """Built from the config as a plain dict, so `load_from_checkpoint` rebuilds it. `encode` / `decode` are what the DiT stage will call."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = c = AEConfig.from_dict(cfg)
        check_ae(c)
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
        check_device(c, self.device.type)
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
            g_adv, d_loss = hinge_gan_losses(self.disc, recon, x)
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
