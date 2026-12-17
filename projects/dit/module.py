"""A latent DiT (Peebles & Xie 2023: adaLN-Zero transformer on latent patches) trained as a rectified flow, with its LightningModule.

Flow time runs from t=0 (noise) to t=1 (data). The condition (class, plus tags in `class+tags`) is added to the time embedding
and enters every block through adaLN. Label `num_classes` is the "null" class and an all-zero tag vector is "no tags": dropping
both is the unconditional case that classifier-free guidance contrasts with.
"""

from __future__ import annotations

import math

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from data import is_ae_ckpt

from zoo.training import JointOptimizer, compile_, load_module, log_images, make_scheduler, muon_class

SIZES = {"Ti": (12, 192, 3), "S": (12, 384, 6), "B": (12, 768, 12), "L": (24, 1024, 16), "XL": (28, 1152, 16)}  # depth, width, heads
FREQ_DIM = 256


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1] (scaled by 1000 so the frequencies cover the range)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


REF_GRID = 16  # every grid spans this many position units, whatever its resolution: 8x8 and 16x16 are the same picture sampled twice


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding of a grid x grid token layout, (1, grid*grid, dim). Cell centres sit at
    (i + 0.5) * REF_GRID / grid, so layouts of different resolution share one coordinate range."""
    def one_d(d: int, pos: torch.Tensor) -> torch.Tensor:
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2))
        out = pos.double().flatten()[:, None] * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)

    pos = (torch.arange(grid) + 0.5) * REF_GRID / grid
    ys, xs = torch.meshgrid(pos, pos, indexing="ij")
    return torch.cat([one_d(dim // 2, ys), one_d(dim // 2, xs)], dim=1).float()[None]


def rope_2d(head_dim: int, grid: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Axial 2D rotary embedding of a grid x grid layout: (cos, sin), each (grid*grid, head_dim / 2). The first half of the angles
    turns with the row, the second with the column, at the same normalised coordinates as `sincos_2d`."""
    quarter = head_dim // 4
    omega = 1.0 / theta ** (torch.arange(quarter, dtype=torch.float64) / quarter)
    pos = (torch.arange(grid) + 0.5) * REF_GRID / grid
    ys, xs = torch.meshgrid(pos, pos, indexing="ij")
    angle = torch.cat([ys.flatten()[:, None] * omega, xs.flatten()[:, None] * omega], dim=1)
    return angle.cos().float(), angle.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, heads, N, head_dim): rotate the pairs (x[i], x[i + head_dim / 2]) by the angles."""
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(dim, hidden, bias=False), nn.Linear(dim, hidden, bias=False), nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.q_norm, self.k_norm = nn.RMSNorm(dim // heads), nn.RMSNorm(dim // heads)  # qk-norm keeps the logits bounded

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


def norm_layer(dim: int, rmsnorm: bool) -> nn.Module:
    """The norm before each modulated sub-layer: no learned scale or shift, adaLN supplies them."""
    return nn.RMSNorm(dim, elementwise_affine=False, eps=1e-6) if rmsnorm else nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, swiglu: bool = False, rmsnorm: bool = False):
        super().__init__()
        self.norm1, self.norm2 = norm_layer(dim, rmsnorm), norm_layer(dim, rmsnorm)
        self.attn = Attention(dim, heads)
        if swiglu:  # the hidden size that keeps the parameter count of the GELU MLP (2/3 of the 4x width, as Llama does), a multiple of 32
            self.mlp = SwiGLU(dim, int(dim * mlp_ratio * 2 / 3 / 32 + 0.5) * 32)
        else:
            self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"), nn.Linear(int(dim * mlp_ratio), dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x: torch.Tensor, c: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(c)[:, None].chunk(6, dim=-1)
        x = x + gate_a * self.attn(self.norm1(x) * (1 + scale_a) + shift_a, rope)
        return x + gate_m * self.mlp(self.norm2(x) * (1 + scale_m) + shift_m)


class DiT(nn.Module):
    """Predicts the velocity v(x_t, t, y, tags) of latents (B, C, H, W)."""

    def __init__(self, channels: int, grids: tuple[int, ...], patch: int, model: str, num_classes: int, num_tags: int,
                 rope: bool = False, swiglu: bool = False, rmsnorm: bool = False, learned_pos: bool = False):
        super().__init__()
        depth, dim, heads = SIZES[model]
        self.channels, self.patch, self.dim, self.head_dim, self.rope, self.learned_pos = channels, patch, dim, dim // heads, rope, learned_pos
        if rope and learned_pos:
            raise ValueError("learned_pos replaces the position table; RoPE has none")
        self.patch_embed = nn.Conv2d(channels, dim, patch, patch)
        for g in grids:  # the token grids (latent side / patch) it will see; `add_grid` makes others before a forward pass
            self.add_grid(g)
        self.time_mlp = nn.Sequential(nn.Linear(FREQ_DIM, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.class_emb = nn.Embedding(num_classes + 1, dim)
        self.tag_emb = nn.Linear(num_tags, dim, bias=False) if num_tags else None  # a multi-hot vector -> the sum of its tags' embeddings
        self.blocks = nn.ModuleList(Block(dim, heads, swiglu=swiglu, rmsnorm=rmsnorm) for _ in range(depth))
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.final_norm = norm_layer(dim, rmsnorm)
        self.final = nn.Linear(dim, patch * patch * channels)
        self.apply(self._init)
        for p in (*(b.ada[-1] for b in self.blocks), self.final_ada[-1], self.final):  # adaLN-Zero: every block starts as the identity
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)
        nn.init.normal_(self.class_emb.weight, std=0.02)
        if self.tag_emb is not None:
            nn.init.normal_(self.tag_emb.weight, std=0.02)

    def add_grid(self, grid: int) -> None:
        """Position tables for a grid x grid token layout: sin-cos added to the tokens, or with RoPE the rotation angles for attention."""
        if self.rope and f"rope_cos_{grid}" not in self._buffers:
            cos, sin = rope_2d(self.head_dim, grid)
            self.register_buffer(f"rope_cos_{grid}", cos, persistent=False)
            self.register_buffer(f"rope_sin_{grid}", sin, persistent=False)
        elif not self.rope and f"pos_{grid}" not in self._buffers and f"pos_{grid}" not in self._parameters:
            if self.learned_pos:  # starts as the sin-cos table, so a 1D token order can be learned from there
                self.register_parameter(f"pos_{grid}", nn.Parameter(sincos_2d(self.dim, grid).clone()))
            else:
                self.register_buffer(f"pos_{grid}", sincos_2d(self.dim, grid), persistent=False)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, tags: torch.Tensor | None = None) -> torch.Tensor:
        b, _, h, w = x.shape
        p, gh, gw = self.patch, h // self.patch, w // self.patch
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # square grids
        rope = None
        if self.rope:
            rope = (getattr(self, f"rope_cos_{gh}"), getattr(self, f"rope_sin_{gh}"))
        else:
            x = x + getattr(self, f"pos_{gh}").to(x.dtype)
        c = self.time_mlp(timestep_embedding(t, FREQ_DIM)) + self.class_emb(y)
        if self.tag_emb is not None and tags is not None:
            c = c + self.tag_emb(tags.to(c.dtype))
        for block in self.blocks:
            x = block(x, c, rope)
        shift, scale = self.final_ada(c)[:, None].chunk(2, dim=-1)
        x = self.final(self.final_norm(x) * (1 + scale) + shift)  # (B, N, p*p*C)
        x = x.view(b, gh, gw, p, p, self.channels).permute(0, 5, 1, 3, 2, 4)  # B C gh p gw p
        return x.reshape(b, self.channels, h, w)


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    """SD3-style shift of flow time (0 = noise, 1 = data): the noise level s = 1 - t becomes shift * s / (1 + (shift - 1) * s), so a
    shift above 1 spends more of the schedule at high noise. 1 is the identity. Training times and the sampler's grid both use it."""
    if shift == 1.0:
        return t
    s = 1 - t
    return 1 - shift * s / (1 + (shift - 1) * s)


@torch.no_grad()
def sample_latents(model: DiT, y: torch.Tensor, tags: torch.Tensor | None, shape: tuple[int, ...], steps: int = 50,
                   cfg_scale: float = 1.0, noise: torch.Tensor | None = None, sampler: str = "euler", t_shift: float = 1.0,
                   cfg_interval: tuple[float, float] = (0.0, 1.0)) -> torch.Tensor:
    """Integrate dx/dt = v from t=0 (noise) to t=1 over `steps` steps of the (shifted) time grid, with classifier-free guidance
    (cfg_scale 1 = plain conditional) applied only while t is inside `cfg_interval`. `heun` is second order: two model evaluations
    per step (except the last), so half the steps cost the same as Euler's."""
    x = torch.randn(len(y), *shape, device=y.device) if noise is None else noise
    null = torch.full_like(y, model.class_emb.num_embeddings - 1)
    null_tags = None if tags is None else torch.zeros_like(tags)
    ts = shift_time(torch.linspace(0, 1, steps + 1, dtype=torch.float64), t_shift).tolist()

    def velocity(x: torch.Tensor, t: float) -> torch.Tensor:
        tt = torch.full((len(y),), t, device=y.device)
        if cfg_scale == 1.0 or not cfg_interval[0] <= t <= cfg_interval[1]:
            return model(x, tt, y, tags)
        both = None if tags is None else torch.cat([tags, null_tags])
        v_cond, v_uncond = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, null]), both).chunk(2)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    for i in range(steps):
        dt = ts[i + 1] - ts[i]
        v = velocity(x, ts[i])
        if sampler == "heun" and i < steps - 1:
            v = (v + velocity(x + dt * v, ts[i + 1])) / 2
        x = x + dt * v
    return x


def to_float8(dit: DiT, recipe: str) -> None:
    """Swaps the attention and MLP Linears of the blocks for torchao's `Float8Linear` in place: float8 matmuls in the forward and
    backward pass, the weights kept in their own precision (parameter names do not change, so a plain `DiT` loads the checkpoint).
    The adaLN modulation Linears stay bf16: they see one row per image (the batch size), too few to gain from float8."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    def eligible(mod: nn.Module, fqn: str) -> bool:
        return isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and ".ada" not in f".{fqn}"

    convert_to_float8_training(dit.blocks, config=Float8LinearConfig.from_recipe_name(recipe), module_filter_fn=eligible)


class LitDiT(L.LightningModule):
    """The DiT, the latent statistics, and the settings that rebuild it. The autoencoder is not part of the checkpoint (a copy is 1.7 GB):
    `generate` loads the autoencoder from `cfg.vae` (the Hugging Face cache) when first asked for pictures."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = c = Config.from_dict(cfg)
        self.num_classes = len(c.class_names)
        self.use_class, self.use_tags = c.cond != "none", c.cond == "class+tags"
        self.dit = DiT(c.latent_channels, tuple(sorted({self._grid(s) for s in c.sizes})), c.patch, c.model, self.num_classes, len(c.tag_vocab) if self.use_tags else 0,
                       rope=c.rope, swiglu=c.swiglu, rmsnorm=c.rmsnorm, learned_pos=c.learned_pos)
        self.register_buffer("latent_mean", torch.zeros(1, c.latent_channels, 1, 1))  # set in on_fit_start
        self.register_buffer("latent_std", torch.ones(1, c.latent_channels, 1, 1))
        self._vae: list = []  # in a list so torch does not register it as a submodule
        self.validations = 0  # finished validation runs, for `sample_every`

    # --- latents and pictures -------------------------------------------------

    def _grid(self, size: int) -> int:
        """Tokens per side of a `size` px image."""
        return size // self.cfg.downsample // self.cfg.patch

    def on_fit_start(self) -> None:
        self.latent_mean.copy_(self.trainer.datamodule.mean)
        self.latent_std.copy_(self.trainer.datamodule.std)

    def _latents(self, latents: torch.Tensor) -> torch.Tensor:
        """A cached latent (B, C, H, W) -> a standardized one."""
        return (latents.float() - self.latent_mean) / self.latent_std

    @property
    def vae(self):
        from diffusers import AutoencoderDC

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if not self._vae:
            ae = AutoencoderDC.from_pretrained(self.cfg.vae, torch_dtype=dtype).eval().requires_grad_(False)
            del ae.encoder  # only the decoder is needed to draw samples
            self._vae.append(ae)
        return self._vae[0].to(self.device, dtype)

    @property
    def tokenizer(self):
        """Our own `ae` tokenizer (cfg.vae is a checkpoint path), EMA weights, fp32; kept out of this module's checkpoint."""
        from ae import LitAE

        if not self._vae:
            self._vae.append(load_module(LitAE, self.cfg.vae).net.requires_grad_(False))
        return self._vae[0].to(self.device)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, chunk: int = 8) -> torch.Tensor:
        """Standardized latents -> images in [-1, 1] (DC-AE in bf16 on CUDA; our tokenizer in fp32)."""
        z = z * self.latent_std + self.latent_mean
        if is_ae_ckpt(self.cfg.vae):
            net, size = self.tokenizer, z.shape[-1] * self.cfg.downsample
            return torch.cat([net.decode(z[i : i + chunk].flatten(2).transpose(1, 2).float(), (size, size)).float() for i in range(0, len(z), chunk)]).clamp(-1, 1)
        vae = self.vae
        return torch.cat([vae.decode(z[i : i + chunk].to(vae.dtype)).sample.float() for i in range(0, len(z), chunk)]).clamp(-1, 1)

    def _cond(self, y: torch.Tensor, tags: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """What the model may see in this mode: `none` hides the class, `class` hides the tags."""
        if not self.use_class:
            y = torch.full_like(y, self.num_classes)
        return y, tags if self.use_tags else None

    @torch.no_grad()
    def generate(self, y: torch.Tensor, tags: torch.Tensor | None = None, steps: int | None = None, cfg_scale: float | None = None,
                 noise: torch.Tensor | None = None, size: int | None = None, sampler: str | None = None, t_shift: float | None = None,
                 cfg_start: float | None = None, cfg_end: float | None = None) -> torch.Tensor:
        """Class labels (and tag vectors) -> images in [-1, 1] of `size` px (default: the largest trained on; a `noise` brings its own).
        The sampler, time shift and guidance interval default to the run's settings."""
        c = self.cfg
        side = noise.shape[-1] if noise is not None else (size or c.sizes[0]) // c.downsample
        self.dit.add_grid(side // c.patch)
        y, tags = self._cond(y, tags)
        if tags is None and self.use_tags:
            tags = torch.zeros(len(y), len(c.tag_vocab), device=y.device)
        z = sample_latents(self.dit, y, tags, (c.latent_channels, side, side), steps or c.sample_steps,
                           c.cfg_scale if cfg_scale is None else cfg_scale, noise, sampler or c.sampler,
                           c.t_shift if t_shift is None else t_shift,
                           (c.cfg_start if cfg_start is None else cfg_start, c.cfg_end if cfg_end is None else cfg_end))
        return self.decode(z)

    # --- training -------------------------------------------------------------

    def setup(self, stage: str) -> None:
        if stage == "fit" and self.cfg.fp8 != "off":
            if self.device.type != "cuda":
                raise SystemExit("--fp8 needs a CUDA GPU")
            to_float8(self.dit, self.cfg.fp8)  # before the compile
        if stage == "fit" and self.cfg.compile:
            compile_(self.dit)

    def _loss(self, z: torch.Tensor, y: torch.Tensor, tags: torch.Tensor, x0: torch.Tensor | None = None, t: torch.Tensor | None = None) -> torch.Tensor:
        """MSE between the predicted and true velocity on the straight path x_t = (1-t) x0 + t z."""
        x0 = torch.randn_like(z) if x0 is None else x0
        t = torch.rand(len(z), device=z.device) if t is None else t
        tb = t[:, None, None, None]
        xt = (1 - tb) * x0 + tb * z
        return F.mse_loss(self.dit(xt, t, *self._cond(y, tags)).float(), (z - x0).float())

    def training_step(self, batch, batch_idx):
        latents, y, tags = batch
        z = self._latents(latents)
        # Drop the whole condition at random so one model learns the conditional and the unconditional velocity (guidance),
        # and each tag on its own, so a partial tag set is in distribution.
        drop = torch.rand(len(y), device=z.device) < self.cfg.class_dropout
        y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        tags = tags * (torch.rand_like(tags) >= self.cfg.tag_dropout) * (~drop)[:, None]
        t = torch.sigmoid(torch.randn(len(z), device=z.device)) if self.cfg.t_sampling == "logit_normal" else torch.rand(len(z), device=z.device)
        loss = self._loss(z, y, tags, t=shift_time(t, self.cfg.t_shift))
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=len(y))
        return loss

    def _eval_step(self, batch, batch_idx: int, prefix: str, size: int) -> None:
        latents, y, tags = batch
        z = self._latents(latents)
        g = torch.Generator(device=z.device).manual_seed(batch_idx)  # fixed noise and times: comparable across epochs and runs
        x0 = torch.randn(z.shape, device=z.device, generator=g)
        t = torch.rand(len(z), device=z.device, generator=g)
        name = f"{prefix}/loss" if size == self.cfg.sizes[0] else f"{prefix}/loss_{size}"  # the largest size is the one checkpoints are chosen on
        self.log(name, self._loss(z, y, tags, x0, t), on_epoch=True, batch_size=len(z), add_dataloader_idx=False)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        self._eval_step(batch, batch_idx, "val", self.cfg.sizes[dataloader_idx])

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        self._eval_step(batch, batch_idx, "test", self.cfg.sizes[dataloader_idx])

    def _log_samples(self, prefix: str, per_class: int = 8) -> None:
        """Rows are classes, columns are samples (all of one unconditional kind with cond=none); the noise is fixed. One grid per size."""
        c, device = self.cfg, self.latent_mean.device
        y = torch.arange(self.num_classes, device=device).repeat_interleave(per_class)
        for size in c.sizes:
            side = size // c.downsample
            g = torch.Generator(device=device).manual_seed(1234)
            noise = torch.randn(len(y), c.latent_channels, side, side, device=device, generator=g)
            images = F.interpolate(self.generate(y, noise=noise), size=min(size, 256), mode="area")
            log_images(self.trainer, f"{prefix}/samples" if size == c.sizes[0] else f"{prefix}/samples_{size}", images, nrow=per_class)

    def on_validation_epoch_end(self) -> None:  # runs with the EMA weights swapped in
        if not self.trainer.sanity_checking:
            self.validations += 1
            if self.cfg.sample_every and self.validations % self.cfg.sample_every == 0:
                self._log_samples("val")

    def on_test_epoch_end(self) -> None:
        self._log_samples("test")

    def configure_optimizers(self):
        cfg = self.cfg
        named = list(self.named_parameters())
        muon = [p for n, p in named if cfg.optimizer == "muon" and p.ndim == 2 and n.startswith("dit.blocks.")]  # torch's Muon takes 2D matrices only: the blocks' linears
        taken = {id(p) for p in muon}
        rest = [p for _, p in named if id(p) not in taken]
        adamw = torch.optim.AdamW(rest, lr=cfg.lr, weight_decay=cfg.weight_decay)
        if not muon:
            opt = adamw
        else:
            muon_cls, impl = muon_class(cfg.muon_impl)
            matrices = muon_cls(muon, lr=cfg.muon_lr or cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.muon_momentum, adjust_lr_fn="match_rms_adamw")
            opt = JointOptimizer([matrices, adamw])
            print(f"Muon ({impl}): {sum(p.numel() for p in muon) / 1e6:.2f}M parameters in {len(muon)} matrices; AdamW: {sum(p.numel() for p in rest) / 1e6:.2f}M")
        return {"optimizer": opt, "lr_scheduler": make_scheduler(opt, self.cfg, int(self.trainer.estimated_stepping_batches))}
