"""DiT settings: one config per command. `Config` is the training run, on top of the shared `RunConfig`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from tyro.conf import Positional

from zoo.paths import runs_root
from zoo.training import RunConfig

Cond = Literal["none", "class", "class+tags"]
ModelSize = Literal["Ti", "S", "B", "L", "XL"]  # DiT-S/B/L/XL: depth, width, heads of Peebles & Xie (2023); Ti is the ViT-Tiny shape (12, 192, 3)


@dataclass
class PrepareConfig:
    """Encode the AFHQv2 images with the frozen autoencoder, once; `train` reads the cached latents."""

    dataset: str = "afhq_v2"  # the image folder under data/ (`<split>/<class>/*.png`): afhq_v2, or faces_256 from the `faces` command
    vae: str = "mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers"  # a diffusers AutoencoderDC (Hub id): 32x downsampling, 32 channels; or the path of an `ae` checkpoint (.ckpt): our own tokenizer, whose tokens are stored as a channels x 16 x 16 grid (use --size 256, what it was trained at)
    batch_size: int = 8  # images per encoder batch; each is encoded with its mirror, and the first stage holds 128 channels at 512x512 (a batch of 64 needs an 8 GiB tensor and runs out of 16 GB)
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"  # the autoencoder's precision (the first batch's reconstruction PSNR is printed as a check); fp32 is the reference
    num_workers: int = 8  # image decoding workers
    limit: int = 0  # encode until this many images are cached (0 = all 15,803); the images come in a fixed shuffled order, so a larger limit later continues where this one stopped
    size: int = 512  # resolution of the images to encode (the originals are 512); each size has its own cache, row-aligned with the others
    mirror: Literal["auto", "none", "encode"] = "auto"  # none = no mirrored copies; encode = also encode each flipped image (exact, doubles the time; for `train --flip`); auto = what the cache already has, none for a new one. A flipped latent is not an option: it reconstructs badly (see assets/mirror_flip.png)
    compile: bool = False  # torch.compile the encoder: a minute of compiling, then fused normalisations (try it: untested here)
    force: bool = False  # discard the cache and start over (a new shuffle)


@dataclass
class FacesConfig:
    """Build the `faces_256` image folder from CelebA-HQ and FFHQ: `<split>/<celeba_hq|ffhq>/*.png` at one resolution, the layout the other commands read (`--dataset faces_256`).
    CelebA-HQ keeps its own split (28,000 train, 2,000 test); FFHQ's last `ffhq_test` images are the test split, the rest train."""

    out: str = "faces_256"  # folder name under data/
    size: int = 256  # resolution to store (FFHQ is 256 already; CelebA-HQ's 1024 px images are resized, antialiased)
    celeba: str = "data/celeba_hq"  # `<split>/<male|female>/*.jpg`
    ffhq: str = "data/ffhq_256/data"  # Hugging Face parquet shards with an `image` column (70,000 rows in order)
    ffhq_test: int = 2000
    num_workers: int = 16  # image encoding threads
    force: bool = False  # rebuild even if it exists


@dataclass
class PixelsConfig:
    """Decode and resize every AFHQv2 image once into one uint8 array, which `ae` then reads instead of decoding PNGs each epoch."""

    dataset: str = "afhq_v2"  # the image folder under data/ (`<split>/<class>/*.png`): afhq_v2, or faces_256 from the `faces` command
    size: int = 256  # resolution to store (3 x size x size bytes per image: 3.1 GB for all 15,803 at 256, 12.4 GB at 512)
    num_workers: int = 8  # image decoding workers
    force: bool = False  # rebuild even if the cache exists


@dataclass
class RFIDConfig:
    """Score tokenizer runs by rFID on the test split (backfills runs trained before `ae` logged it): each run's best checkpoint, EMA weights."""

    runs: list[str] = field(default_factory=list)  # run ids (default: every `ae` run under runs/ with a checkpoint)
    last: bool = False  # use last.ckpt instead of the best checkpoint
    batch_size: int = 64
    wandb: bool = True  # also write test/rfid into the run's W&B summary (the run must exist there); the result is always saved as <run dir>/rfid.json
    rescore: bool = False  # score again even when <run dir>/rfid.json already holds this checkpoint's score (by default it is only pushed to W&B)


@dataclass
class Config(RunConfig):
    """Train a latent DiT (rectified flow) on the cached AFHQv2 latents. Keeps the best checkpoint by val/loss."""

    dataset: str = "afhq_v2"  # the image folder under data/ (`<split>/<class>/*.png`): afhq_v2, or faces_256 from the `faces` command
    vae: str = "mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers"  # must be one `prepare` has encoded (a Hub id, or the path of an `ae` checkpoint); sampling decodes with it
    model: ModelSize = "B"
    sizes: list[int] = field(default_factory=lambda: [512])  # image resolutions to train on, each from its own `prepare --size` cache; e.g. 256 512 mixes them (one per batch, random), and validation runs per size (val/loss is the largest's)
    patch: int = 1  # latent patch size (the 16x16 latent / 1 = 256 tokens)
    cond: Cond = "class"  # none = unconditional, class = cat / dog / wild, class+tags = also the tags `tagger` holds
    tagger: str = ""  # the tagger dataset whose tags condition the model (cond=class+tags); its items are matched by image path
    tag_min_count: int = 50  # tags on fewer of the images are left out of the vocabulary
    class_dropout: float = 0.1  # chance of dropping the whole condition (class and tags), which enables classifier-free guidance
    tag_dropout: float = 0.3  # chance of dropping each tag on its own, so the model also handles partial tag sets
    val_size: int = 500  # held out from the train split for checkpoint selection; the official test split is the test set
    flip: bool = False  # train on mirrored latents too, at random per sample (needs a cache made with `prepare --mirror encode`)
    batch_size: int = 64
    lr: float = 1e-4  # peak of the schedule
    weight_decay: float = 0.0  # AdamW
    rope: bool = False  # 2D rotary position embedding in the attention, instead of adding a sin-cos table to the tokens
    learned_pos: bool = False  # learned position embeddings (initialised sin-cos) in place of the fixed table; set automatically for a tokenizer's 1D tokens, whose order is not an image grid (not with --rope)
    swiglu: bool = False  # SwiGLU MLP (same parameter count) in place of the GELU MLP
    rmsnorm: bool = False  # RMSNorm in place of LayerNorm before each modulated sub-layer
    fp8: Literal["off", "tensorwise"] = "off"  # tensorwise: the attention and MLP Linears of the blocks multiply in float8 (torchao, dynamic per-tensor scaling; CUDA only); the adaLN modulation, embeddings and output layer stay bf16
    t_shift: float = 1.0  # SD3-style time shift: above 1 spends more of the schedule at high noise (training times and the sampler's grid); 1 = off
    optimizer: Literal["adamw", "muon"] = "adamw"  # muon: Muon on the 2D matrices inside the blocks, AdamW (`lr`, `weight_decay`) on the rest
    muon_lr: float = 0.0  # peak LR of the Muon matrices, in AdamW units (torch's match_rms_adamw scaling); 0 = same as `lr`
    muon_momentum: float = 0.95  # Muon momentum (Nesterov)
    muon_impl: Literal["auto", "batched", "torch"] = "auto"  # auto = the best that runs (today batched); batched = zoo.training.BatchedMuon (torch's update rule with the Newton-Schulz iteration stacked per shape: far fewer kernel launches); torch = torch.optim.Muon (a Python loop over the matrices)
    t_sampling: Literal["logit_normal", "uniform"] = "logit_normal"  # training flow times: logit-normal favours the middle (SD3); validation always uses uniform times
    val_every: int = 1  # epochs between validations (val/loss, which picks the best checkpoint, is only updated then)
    sample_every: int = 1  # log the sample grid every this many validations (0 = never during training; the test grid is always logged)
    sample_steps: int = 50  # Euler steps for the sample grids logged each epoch
    cfg_scale: float = 2.0  # guidance scale for those grids
    cfg_start: float = 0.0  # guidance is applied only for flow times in [cfg_start, cfg_end] (0 = pure noise, 1 = data): raising cfg_start switches it off at the noisiest steps, the guidance interval of Kynkaanniemi et al. 2024
    cfg_end: float = 1.0
    sampler: Literal["euler", "heun"] = "euler"  # heun is second order: twice the model evaluations per step (so half the steps cost the same)
    epochs: int = 100
    warmup: int = 500
    lr_schedule: Literal["constant", "cosine", "linear", "onecycle"] = "constant"
    grad_clip: float = 1.0
    ema: float = 0.9995  # decay of the weight average; validation, samples and the sampler use it
    log_every: int = 50
    # set from the cached latents (and the tagger dataset) by cli.py; they rebuild the network from a checkpoint
    latent_channels: int = 4
    downsample: int = 32  # image pixels per latent cell (the autoencoder's), set from the cache; sampling needs it
    class_names: list[str] = field(default_factory=list)
    tag_vocab: list[str] = field(default_factory=list)


@dataclass
class AEConfig(RunConfig):
    """Train a TiTok-style 1D tokenizer (a ViT autoencoder with `num_tokens` latent tokens per image) on AFHQv2 pixels. Keeps the best checkpoint by val/loss."""

    dataset: str = "afhq_v2"  # the image folder under data/ (`<split>/<class>/*.png`): afhq_v2, or faces_256 from the `faces` command
    size: int = 256  # training resolution (a multiple of patch_size); the network runs at any size, so 512 can be reached by a later run with --init
    patch_size: int = 16  # pixels per patch side
    width: int = 384  # transformer width (a multiple of heads)
    depth: int = 6  # blocks in the encoder and in the decoder
    num_reads: int = 0  # 0 = full joint attention; >0 = this many evenly spaced patch reads into latents, then a cross-attention decoder
    attn_impl: Literal["sdpa", "metal"] = "sdpa"  # metal = fused MPS attention for 64-wide heads on short sequences, SDPA elsewhere
    mps_kernels: Literal["off", "auto", "fused"] = "off"  # eager Apple Silicon optimizations in addition to --attn-impl: auto = tuned for M3 Pro, fused = also use Metal 3x3 convolutions; use --no-compile
    heads: int = 6
    mlp_ratio: float = 4.0
    enc_registers: int = 0  # extra learned tokens in the encoder that are read and written by the attention but dropped at the output (ViT registers): scratch space kept out of the latent tokens
    dec_registers: int = 0  # the same in the decoder (after the mask and code tokens); neither side's registers are rotated by --rope or given a position
    num_tokens: int = 256  # latent tokens per image, whatever its size (256 = a 16x16 grid, the shape the DiT reads at patch 1)
    quantizer: Literal["none", "fsq"] = "none"  # none = continuous tokens bounded by tanh (what a diffusion model wants); fsq = finite scalar quantization, discrete codes
    latent_dim: int = 16  # channels per token (quantizer none); fsq uses len(levels)
    levels: list[int] = field(default_factory=lambda: [8, 8, 8, 5, 5, 5])  # fsq levels per channel: the codebook has prod(levels) entries
    pos_grid: int = 16  # side of the learned position grid, resized to each image's patch grid
    spatial_width: int = 16  # decoder feature channels during progressive upsampling to RGB; 0 = the original linear RGB patch projection
    rope: bool = False  # 2D rotary embedding on the patch tokens' attention (the learned absolute grid stays; the latent tokens are not rotated); head dim must divide by 4
    swiglu: bool = False  # SwiGLU MLPs (the same parameter count as the GELU ones)
    rmsnorm: bool = False  # RMSNorm in place of LayerNorm
    moe_experts: int = 0  # > 0 turns the MLPs into a mixture of experts: this many routed experts per layer (2 + 1 shared = 3 experts in total); 0 = dense MLPs
    moe_shared: int = 1  # shared experts every token passes through (one MLP this many experts wide)
    moe_top_k: int = 1  # token routing: the routed experts each token uses; expert routing: the average number per token
    moe_expert_mult: float = 0.0  # an expert's hidden size as a fraction of the dense MLP's, in SwiGLU terms; 0 = 1 / (moe_shared + moe_top_k), which keeps the active parameters equal to the dense MLP's
    moe_first_dense: int = 1  # leading blocks (of the encoder and of the decoder) that keep a dense MLP
    moe_in: Literal["both", "encoder", "decoder"] = "both"  # which transformer gets the experts
    moe_routing: Literal["token", "expert"] = "token"  # token = each token picks its top-k experts (softmax gate, balance loss); expert = each expert picks its top tokens in a sequence (always balanced, no balance loss, a token may get none: the shared expert covers it)
    moe_impl: Literal["auto", "triton", "dense"] = "auto"  # token routing: triton = the sparse Triton kernels of zoo.gmm (CUDA, bf16 or fp16: only the chosen experts are computed), dense = every expert on every token masked by the gate (any device, slower); auto = triton on CUDA with bf16, else dense. Expert routing ignores it
    moe_aux: float = 0.01  # token routing: weight of the expert balance loss, added to the training loss only; 0 = none, the router may collapse
    compile_loss: bool = True  # with `compile`: also compile the LPIPS and edge losses of the training step (they run eagerly otherwise: about 40 ms of a 230 ms step at width 384, batch 128); evaluation always runs them eagerly
    fft_weight: float = 0.0  # weight of a frequency-domain loss for fine detail (--fft-mode); 0 = off. val/hf_power (the fraction of the target's power above 1/8 cycle per pixel that the reconstruction has) is always logged
    fft_mode: Literal["amp", "wamp", "lap", "focal"] = "amp"  # amp = log-amplitude spectrum L1 of the luminance, weighted up with frequency (energy, not phase; one fixed noise burst can satisfy it: seen as a speckle blob at the same place in every image); wamp = the same per 32 px window (a lattice of dots, one per 16 px cell, still pays: seen in a run); lap = Laplacian pyramid L1, finer bands weighted up; focal = focal frequency loss on the RGB complex spectra (phase too, about 4x the cost)
    refine_width: int = 0  # > 0 adds a small convolutional head after the decoder's unpatchify (this many channels, residual, starts as the identity): it mixes pixels across the patch boundaries, where the seams are. Try 32
    refine_layers: int = 3  # convolutions in that head (at least 2)
    refine_impl: Literal["auto", "triton", "cudnn"] = "auto"  # the head's kernels: triton = the fused Triton kernels of refine.py (CUDA, bf16 or fp16, width 16, 32 or 64: 2 to 4x faster than cuDNN, same checkpoints), cudnn = nn.Conv2d, auto = triton where it can run
    edge_weight: float = 0.0  # weight of a multi-scale image-gradient L1 (sharper edges, no extra network); try 1.0. val/edge is always logged; val/loss is not changed by it
    l1_weight: float = 1.0
    lpips_weight: float = 1.0  # 0 turns the perceptual loss off (val/lpips is still logged unless lpips_net is none)
    lpips_net: Literal["vgg", "alex", "squeeze", "none"] = "vgg"  # backbone; the torchvision weights are downloaded once (VGG16 is 528 MB). none: LPIPS is never built, not in the loss and not in the metrics (val/loss is L1 alone)
    pgn_every: int = 0  # > 0: the perceptual loss (--lpips-net, --lpips-weight) comes from a perceptual gradient network (pgn.py) on all but every this-many-th step; on those steps the true LPIPS gradient is computed, used, and trains the network. 0 = the true LPIPS every step. Try 4
    pgn_warmup: int = 500  # optimizer steps at the start that use the true gradient every step, while the network is still learning to predict it
    pgn_min_cos: float = 0.5  # the network is used only while its running cosine with the true gradient (pgn/cos_ema, measured on the true-gradient steps) is at least this; below it every step computes the true gradient
    pgn_chunk: int = 32  # images per pass of the LPIPS network when it computes the true gradient (it does not fit in memory at a batch of 128); 0 = the whole batch
    pgn_width: int = 32  # channels of the gradient network's first stage (a UNet: 1x, 2x, 4x, 4x)
    gan_weight: float = 0.0  # > 0 adds a PatchGAN hinge loss and trains a discriminator; 0.05 is the usual weight. Do it as a later run: --init <the reconstruction checkpoint> --train decoder-head
    gan_start: int = 0  # optimizer step at which the GAN terms switch on
    disc_width: int = 64
    train: list[str] = field(default_factory=lambda: ["all"])  # what to train: all, middle (next to the latent), decoder-head (next to the pixels), or parameter-name prefixes such as decoder.out
    init: str = ""  # checkpoint whose network weights to start from (a new run: optimizer and schedule start fresh)
    flip: bool = True  # random horizontal flips of the training images
    val_size: int = 500  # held out from the train split for checkpoint selection; the official test split is the test set
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 0.01  # on the weight matrices only
    optimizer: Literal["adamw", "muon"] = "adamw"  # muon: Muon on the 2D weights of the transformer blocks (not the routers), AdamW (`lr`, `weight_decay`, betas 0.9 0.99) on the rest
    muon_lr: float = 0.0  # peak LR of the Muon matrices, in AdamW units (torch's match_rms_adamw scaling); 0 = same as `lr`
    muon_momentum: float = 0.95  # Muon momentum (Nesterov)
    muon_impl: Literal["auto", "batched", "torch"] = "auto"  # auto = the best that runs (today batched); batched = zoo.training.BatchedMuon (torch's update rule with the Newton-Schulz iteration stacked per shape: far fewer kernel launches); torch = torch.optim.Muon (a Python loop over the matrices)
    epochs: int = 50
    warmup: int = 500
    lr_schedule: Literal["constant", "cosine", "linear", "onecycle"] = "cosine"
    grad_clip: float = 1.0
    ema: float = 0.999
    log_every: int = 50

    @classmethod
    def from_dict(cls, d: dict):
        # Checkpoints saved before the spatial head only have the linear RGB projection.
        return super().from_dict({"spatial_width": 0, **d})


@dataclass
class BenchConfig(AEConfig):
    """Time the tokenizer's training step under each MoE variant, with the model flags of `ae` (give the same ones): forward, backward and the L1, edge and balance losses; with `--full` also LPIPS, gradient clipping, the optimizer (AdamW, or `--optimizer muon` in the `--muon-impl` implementation) and the EMA update, which is what a real step does (no data loading or logging). Needs a free GPU."""

    variants: list[str] = field(default_factory=lambda: ["dense", "token-triton", "token-dense", "expert"])  # dense = no experts; token-triton, token-dense = token routing with --moe-impl triton / dense; expert = expert routing
    full: bool = False  # add LPIPS (--lpips-net), gradient clipping, the optimizer step (--optimizer, --muon-impl) and the EMA update to the timed step
    steps: int = 30  # timed steps per variant
    warmup_steps: int = 8  # steps before the timing (compile, CUDA graphs)
    profile: bool = False  # also print each variant's 12 most expensive CUDA kernels over 5 steps


@dataclass
class SampleConfig:
    """Generate a grid (rows = classes) from a checkpoint, with the EMA weights if the run had them."""

    ckpt: Positional[Path]  # checkpoint of `train`
    classes: list[str] | None = None  # class names to draw (default: all)
    tags: list[str] = field(default_factory=list)  # tags every sample carries (a cond=class+tags checkpoint)
    per_class: int = 8  # samples per class
    size: int | None = None  # image resolution to draw (default: the largest the run trained on); sizes it did not see work only if close to them
    steps: int | None = None  # Euler steps (default: the run's sample_steps)
    cfg: float | None = None  # classifier-free guidance scale, 1 = off (default: the run's cfg_scale)
    cfgs: list[float] | None = None  # a guidance-scale sweep: one grid per scale, same noise (overrides --cfg); files are named <out>_cfg<scale>
    sampler: Literal["euler", "heun"] | None = None  # default: the run's
    t_shift: float | None = None  # default: the run's (a model trained with a shift should be sampled with it)
    cfg_start: float | None = None  # guidance interval, as in training (default: the run's)
    cfg_end: float | None = None
    seed: int = 0
    out: Path = runs_root("dit") / "sample.png"


@dataclass
class MirrorConfig:
    """Compare the two ways to make a mirrored latent (`prepare --mirror encode|flip`) on a few images: a figure of the reconstructions."""

    vae: str = "mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers"
    per_class: int = 2  # images per class (cat, dog, wild), the first of the train split in the cache's shuffled order
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    out: Path = Path(__file__).parent / "assets" / "mirror_flip.png"
