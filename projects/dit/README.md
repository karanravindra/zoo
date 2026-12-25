# DiT

A latent diffusion transformer on AFHQv2 (cats, dogs, wildlife) at 512 px. A frozen DC-AE autoencoder
(`mit-han-lab/dc-ae-lite-f32c32-sana-1.1`, 32x downsampling, via its `-diffusers` twin) turns each image into a 32x16x16 latent; a DiT-B/1 (256 tokens) learns a
rectified flow from noise to those latents, with classifier-free guidance. The conditioning is switchable, so the same code
trains unconditional, class-conditioned and class+tag-conditioned models for comparison.

| | |
| --- | --- |
| W&B project | `dit`, group = `--cond` (or `--group`) |
| Data | `data/afhq_v2/{train,test}/{cat,dog,wild}/*.png` (14,336 train, 1,467 test, 512 px), latents cached under `data/afhq_v2/latents/<vae>/` |
| Local run files | `<RUNS_ROOT>/dit/<run id>/` |
| Extra dependencies | the `dit` uv group (`diffusers`): `uv run --group dit ...` |

```
uv run --group dit projects/dit/cli.py prepare --limit 2000    # encode 2,000 images ; a later `prepare --limit 5000` continues, no `--limit` = all (~1 GB of float16)
uv run --group dit projects/dit/cli.py prepare --size 256 --limit 2000   # the same images at 256 px, its own cache (rows aligned with the 512 px one)
uv run --group dit projects/dit/cli.py train                   # class-conditioned DiT-B/1
uv run --group dit projects/dit/cli.py train --sizes 256 512   # mixed resolutions (needs both caches)
uv run --group dit projects/dit/cli.py train --cond none       # unconditional
uv run --group dit projects/dit/cli.py train --cond class+tags --tagger afhq   # classes plus the tags of the tagger dataset `afhq`
uv run --group dit projects/dit/cli.py sample <checkpoint> --tags fur:orange   # a grid, rows = classes
```

The other subcommands of `cli.py` are `faces`, `images`, `ae`, `rfid`, `bench` and `mirror`, each described below; `<command> --help` lists its flags.

`train --help` lists every flag. Useful ones: `--model Ti|S|B|L|XL`, `--batch-size` (lower it if B/1 runs out of the 16 GB),
`--dev --no-compile --max-steps 5` for a throwaway smoke run, `--wandb offline` for no network.

## Layout

| Path | What is in it |
| --- | --- |
| `cli.py` | the one entry point, a tyro subcommand per step |
| `config.py` | every command's settings, grouped by option, and the checks on which settings go together (`check_*`) |
| `data.py` | the image folders, the latent and pixel caches and the datamodules |
| `module.py` | the DiT, the sampler and `LitDiT` |
| `ae.py` | the tokenizer (`TiTok`) and `LitAE` |
| `layers/` | `moe`, `bottleneck` (continuous or FSQ), `position` (sin-cos, RoPE, the learned grid), `heads` (which kernels run the refine head), `fp8` |
| `kernels/` | the tokenizer's own kernels: `titok.py` + `titok.metal` (Metal), `refine.py` (Triton) |
| `optim/` | what is trained and by which optimizer: `tokenizer`, `dit` |
| `commands/` | the longer subcommands: `prepare` (also `images`, `faces`), `rfid`, `bench`, `sample` (also `mirror`) |
| `evals/` | `rfid` (Inception features and the Fréchet distance) |
| `tests/` | `uv run --group dit pytest projects/dit/tests` from the repo root (CUDA and Triton tests are skipped without them) |
| `sweeps/`, `assets/`, `notes/` | the W&B sweep config, the mirror figure, write-ups |

Shared code used here: `zoo.nn.image` (reconstruction and frequency losses, LPIPS, the perceptual gradient network, the PatchGAN, the decoder heads), `zoo.kernels.mps` (Metal attention and Muon),
`zoo.kernels.gmm` (Triton experts), `zoo.nn.mlp.SwiGLU` and `zoo.training` (`BatchedMuon`, `JointOptimizer`). Their tests are in the repo's `tests/`.

The options of the tokenizer, each off or at its plain value by default:

| Option | Switched on by | Code |
| --- | --- | --- |
| RoPE, SwiGLU, RMSNorm | `--rope`, `--swiglu`, `--rmsnorm` | `layers/position.py`, `zoo.nn.mlp` |
| Recurrent patch reads | `--num-reads N` | `ae.py` (`Block`, `Encoder`, `Decoder`) |
| Registers | `--enc-registers N`, `--dec-registers N` | `ae.py` |
| Discrete tokens | `--quantizer fsq` | `layers/bottleneck.py` |
| Mixture of experts | `--moe-experts N` | `layers/moe.py` |
| Refine head | `--refine-width N` | `zoo.nn.image.refine_head`, `layers/heads.py`, `kernels/refine.py` |
| Metal | `--attn-impl metal`, `--mps-kernels auto\|fused` | `zoo.kernels.mps`, `kernels/titok.py` |
| Edge and frequency losses | `--edge-weight W`, `--fft-weight W` | `zoo.nn.image.losses` |
| Perceptual gradient network | `--pgn-every K` | `zoo.nn.image.pgn` |
| PatchGAN | `--gan-weight W` | `zoo.nn.image.gan` |
| Muon, partial training | `--optimizer muon`, `--train ...` | `optim/tokenizer.py` |

## Resolutions

`prepare --size N` encodes the images resized to N px into their own cache (512 keeps the plain name); with the 32x autoencoder a
256 px image is an 8x8 latent (64 tokens) and a 512 px one 16x16 (256 tokens). The caches share one shuffled order, so they are
row-aligned (tags and splits agree). `train --sizes 256 512` trains on both: the rows are shuffled once per epoch and each batch gets
one resolution at random, so a batch never mixes shapes (`torch.compile` recompiles once per shape). It is a scale augmentation
and a cheaper way to learn the layout: the 256 px copies are the same photos, so it does not add new content.

- Position embeddings are normalised: every token grid spans the same coordinate range, so 8x8 and 16x16 are one picture sampled at two
  resolutions. (This differs from the first version, whose table was not normalised.) The model is not told the resolution except
  through that spacing.
- Validation and test run once per size: `val/loss` is the largest size's (it picks the checkpoint), `val/loss_256` the others'. Sample
  grids are logged per size (`val/samples`, `val/samples_256`). The latent statistics are the largest size's, used for every size.
- `sample --size 256` draws at another resolution; one the run did not train on may work if it is close, but is untested.

## Conditioning

- `none`: the class is hidden, so the model is unconditional.
- `class`: the folder name (cat / dog / wild), as a learned embedding.
- `class+tags`: also a multi-hot vector over the tagger's tags (those on at least `--tag-min-count` images), embedded as the sum
  of the tags' embeddings. Pass the tagger dataset's name as `--tagger`. The tagger keeps its own renumbered copies of the images, so
  items are matched to ours by file content (md5, once, cached in `data/afhq_v2/latents/tagger-<name>-paths.parquet`; delete it if you
  re-embed the dataset). Tags are read at train time: retagging needs no `prepare`.
- All of it is added to the time embedding and enters every block through adaLN-Zero. `--class-dropout` drops the whole condition
  (the unconditional case that guidance contrasts with); `--tag-dropout` drops each tag on its own, so partial tag sets work.

Comparing modes: `val/loss` is not a fair score, because the more the model is told, the lower the loss gets by construction (it
measures how much the condition explains, not how good the pictures are). Judge by sample quality (FID, per-class and per-tag
fidelity) at equal steps; `sweeps/conditioning.yaml` runs the three modes. An FID command is not written yet.

## Ablation flags

All off by default, so the plain run is the baseline; change one at a time.

| Flag | What it does |
| --- | --- |
| `--enc-registers N`, `--dec-registers N` | ViT registers: N extra learned tokens (default 0) after the latent tokens in the encoder and in the decoder, which take part in the attention and are dropped at the output, so scratch computation does not land on the latent codes or the mask tokens. No position, not rotated by `--rope`. At 0 there are no parameters (older checkpoints load as they are); with `--init` the new tokens start fresh. About +1% cost per 4 registers at 384 tokens |
| `--rope` | 2D rotary embedding in the attention instead of the sin-cos table added to the tokens (same normalised coordinates, so it works across `--sizes`) |
| `--swiglu` | SwiGLU MLP with the same parameter count (-0.1%) as the GELU one |
| `--rmsnorm` | RMSNorm instead of LayerNorm before each modulated sub-layer |
| `--t-shift S` | SD3 time shift: S > 1 spends more of the schedule at high noise. It applies to the training times and to the sampler's grid, so sample with the shift the model was trained with (the default). Validation times stay uniform, so `val/loss` is comparable across shifts |
| `--optimizer muon` | Muon on the blocks' 2D matrices (`--muon-lr`, `--muon-momentum`, `--muon-impl batched\|torch`), AdamW on the rest, through `zoo.training.JointOptimizer` |

Sampling options need no retraining and are flags of `train` (for the logged grids) and `sample`:

| Flag | What it does |
| --- | --- |
| `--sampler heun` | second-order: two model evaluations per step, so use about half the `--steps` for the same cost |
| `--steps N` | Euler or Heun steps |
| `--cfg-start` / `--cfg-end` | apply guidance only for flow times in that interval (0 = noise, 1 = data); `--cfg-start 0.3` switches it off at the noisiest steps |
| `sample --cfgs 1 2 3 4` | a guidance-scale sweep: one grid per scale, the same noise, files named `<out>_cfg<scale>` |

None of these has been run on the real data or the GPU.

## Our own autoencoder (`ae`)

`cli.py ae` trains a TiTok-style 1D tokenizer (Yu et al., "An Image is Worth 32 Tokens") on the AFHQv2 pixels, in place of the pretrained
DC-AE. Its network and `LitAE` are in `ae.py`, its settings are `AEConfig` in `config.py`, its data `ImageData` in `data.py`.

- **Network.** A ViT encoder reads the patches plus `--num-tokens` learned latent tokens and keeps only the latent tokens; a ViT decoder
  gets those tokens beside one mask token per patch. A convolutional head (`--spatial-width 16`) mixes neighboring patch features and
  upsamples them in learned 2× stages before writing RGB. `--spatial-width 0` selects the original linear RGB patch projection, which
  existing checkpoints still use automatically when loaded for inference or scoring. With `--init`, match the source run's
  `--spatial-width` to keep its output head. To try the new head on an old tokenizer, pass `--init <ckpt> --train decoder-head` and
  match the other architecture flags; the spatial head starts fresh and the encoder stays frozen.
  The latent is `num_tokens` x `channels` (256 x 16 = 4,096 numbers) whatever the image size: only the patch grid grows with it. Position
  embeddings are one learned grid, resized to the image, so a model trained at 256 px also decodes 512 px (what it gets wrong there is
  what `--init` at `--size 512` adapts).
- **Latent.** `--quantizer none` (default): continuous tokens bounded by tanh, what a diffusion model wants. `--quantizer fsq`: discrete
  tokens (finite scalar quantization, `--levels`), if you want a codebook.
- **Losses.** L1 + LPIPS (VGG). `val/loss` is those two terms alone (the same number with or without the GAN), and picks the best
  checkpoint; `val/psnr`, `val/ssim`, `val/lpips` and a `val/recon` grid (top row images, bottom row reconstructions) go to W&B.
  The LPIPS backbone's torchvision weights are downloaded on first use. `--lpips-net none` skips LPIPS entirely (never built, no
  `val/lpips`, `val/loss` is L1 alone): faster steps, softer reconstructions.
- **Perceptual gradient network (`--pgn-every K`).** Replaces the LPIPS backward pass on most steps (Nikulin et al., arXiv:2105.01957; `zoo.nn.image.pgn`). A 1.75M-parameter UNet takes the reconstruction and the
  target and predicts the gradient of the LPIPS loss with respect to the reconstruction; the tokenizer is trained on that prediction. On every K-th step (and every step of the first `--pgn-warmup`, 500)
  the true gradient is computed (the LPIPS network on `--pgn-chunk` images at a time: VGG at a batch of 128 does not fit in 16 GB), used for the tokenizer exactly as without PGN, and trains the student
  (MSE to the true gradient, in units of its running RMS). It needs `--lpips-net` vgg, alex or squeeze (the teacher, also the `val/lpips` metric: validation always scores the true LPIPS). Logged on every
  step, measured on the true-gradient steps: `pgn/cos` (cosine between the student's prediction and the true gradient on the batch, before the student learns from it: the number to watch, the paper's
  downstream values were 0.6 to 0.8), `pgn/mse`, `pgn/scale`, `stats/grad_norm_pgn`. As in the paper the student outputs a proxy target image (bounded to `1.1 * tanh(x)`) and the tokenizer is pushed by the gradient of an MSE to it; unlike the paper the student's loss is the MSE to the true gradient plus
  (1 - cosine), with no VGG or L1 term, and the student is only used while its running cosine is above `--pgn-min-cos`. Step time at batch 128, 256 px, w192/d6 with the refine head (RTX 5070 Ti, compiled): true VGG every step 466 ms, `--pgn-every 4` 190 ms, `--pgn-every 8` 137 ms (the non-refresh
  steps take 98 ms, a tokenizer without LPIPS about 80). Whether the student keeps VGG's benefit for rFID is the experiment, not a given.
  `--pgn-every 1` is the true LPIPS on every step through the same chunked path (the control that fits in memory at a batch of 128, where plain `--lpips-net vgg` runs out of it).
- **GAN, as a later run.** `--gan-weight 0.05` adds a PatchGAN hinge loss and trains a discriminator beside the tokenizer (one
  optimizer: the generator's term runs through the discriminator with detached weights). Start it from the reconstruction run, tuning
  only the decoder, so the tokens do not move: `--init <ckpt> --train decoder-head --gan-weight 0.05 --lr 5e-5`. `--train` also takes
  `middle` or parameter-name prefixes; `--gan-start` delays the GAN by some steps. With a GAN the tokenizer's and the discriminator's gradients are clipped separately (`--grad-clip` each) and their norms logged as `stats/grad_norm_g` / `stats/grad_norm_d` (the generic `stats/grad_norm` is the joint one, before clipping).

- **Sharper, faster-converging variants (flags, all off by default).**
  - `--refine-width 32` (`--refine-layers 3`): a small convolutional head on the RGB output, added residually and starting as the
    identity (its last convolution is zero-initialised). It mixes pixels across the 16 px patch boundaries, where the seams are. Cost per image at 256 px,
    forward plus backward: +4.3 GFLOP (7%) at width 32, +1.2 GFLOP (2%) at width 16, on a 59 GFLOP model. `--train decoder-head` includes it, so a `--init` run can add it to a finished tokenizer.
  - `--edge-weight 1.0`: a multi-scale L1 between the images' finite-difference gradients (3 scales), for sharper edges with no extra network.
    `val/edge` is always logged; `val/loss` (the checkpoint monitor) does not include it, so runs stay comparable.
  - `--optimizer muon` (`--muon-lr`, `--muon-momentum`, `--muon-impl`): Muon (`match_rms_adamw` scaling, so the LR is in AdamW units: `--lr` carries over)
    on the 2D weights of the encoder and decoder blocks, AdamW (`--lr`, `--weight-decay` on the matrices, betas 0.9 0.99) on the rest: the patch embedding, latents and
    position embeddings, norms, biases, in/out layers, the refine convolutions, an MoE router and the experts' 3D tensors; `--muon-lr 0` = the same peak as `--lr`.
    Both sit behind `zoo.training.JointOptimizer`, so the schedule scales them together (their LR ratio stays fixed). The AdamW baseline is unchanged.
    `--muon-impl auto` (default) picks the best one that runs, today `zoo.training.BatchedMuon` (what the `muon_class` function in `zoo.training.optim` decides, for every project); `batched` and `torch` force `BatchedMuon` and `torch.optim.Muon`. They are the same optimizer (same update rule, same state,
    a checkpoint of one resumes in the other); the difference is the speed. torch's loops over the matrices in Python, about 23 aten ops each (1,382 per step for the 60
    matrices of the width-192 model), so the GPU idles while the CPU launches them: on the RTX 5070 Ti (W&B, width 192, depth 6 + 6, SwiGLU, batch 128) it ran 13.3 steps/s
    against AdamW's 18.5. `BatchedMuon` stacks the matrices of one shape (every `qkv`, every `proj`, ...) and runs the Newton-Schulz iteration as `bmm` calls over the stack,
    with the momentum, the decay and the update as `torch._foreach_*` calls: 104 aten ops per step for the same model (counted on the CPU), independent of the depth.
    Checked on the CPU (`tests/test_muon.py`, `projects/dit/tests/test_optim.py`): same parameters as torch's after several steps (bit-identical on this CPU, within bf16 rounding in general), the same
    checkpoint round trip, and a Lightning run stopped and resumed from `last.ckpt` equal to the uninterrupted one. Measured on the CPU with the shapes shrunk 24x (so that
    the launch overhead is what is timed; the real shapes there time a slow bf16 matmul): 7.2 ms a step for torch's, 3.0 ms for the batched one. **Not measured on the
    GPU yet** (it was busy): time it with `cli.py bench --full --variants dense --optimizer muon --muon-impl torch` (and `batched`) with the model flags of the run.
  - `--fft-weight W --fft-mode amp|wamp|lap|focal`: a frequency-domain loss for fine detail, off at weight 0. `amp` is the L1 of the log amplitude spectra of the
    luminance, weighted up with the frequency (the right amount of detail at each frequency, not its exact phase, which a 2 kbit code cannot carry).
    **`amp` was exploited** (`refine-fft-amp-7`, epoch 3): every reconstruction had a saturated speckle blob at the same patch (row 7, column 9), whatever the face; the
    phase is free, so one fixed burst of noise raises the amplitude at every frequency for every image at almost no L1 cost (on a toy at 256 px it removes 11.5% of the loss),
    and its `hf_power` (0.414 at epoch 3) was partly speckle energy. `wamp` is the same loss per 32 px window (Hann-tapered, stride 16, so 225 windows at 256 px): one burst
    helps only the windows it falls in (0.8% of the loss on the same toy) and texture in the wrong place is punished, **but it does not fix the exploit**: `refine-fft-wamp-6` (epoch 3)
    grew a regular lattice of tiny saturated dots, one per 16 px cell (the window stride and the patch size; the error spectrum has peaks at multiples of 16 cycles per image, 4.2 times the
    median against 1.4 for the baseline and for `lap`), and a toy lattice of 2 x 2 px dots removes 4 to 12% of both amplitude losses and nothing of `lap`'s. Any loss that sees only amplitudes
    can be paid with noise placed anywhere, so `amp` and `wamp` are not recommended; `lap` (phase-aware) showed neither artifact. Gradient-matched weight of `wamp` about 5.7 (5.3 to 6.1).
    `lap` is a
    Laplacian pyramid L1 (4 bands of 2 to 32 px periods, weighted 8, 4, 2, 1 from the finest: an earlier version had the weights the other way round, so the coarse bands counted most; fixed before any run used it); `focal` the focal frequency loss on the RGB complex spectra (phase too; about 4 times the cost).
    The FFTs run in float32 under autocast, and the losses are compiled with the others (`--compile-loss`). Cost per step at batch 128, 256 px (compiled,
    forward + backward, the loss alone, RTX 5070 Ti): edge 2.7 ms, `amp` 3.0, `lap` 2.3, `focal` 10.9, against a step of about 180 ms.
    Weights that give the same gradient norm as `--edge-weight 1` on real reconstructions (two different models agreed): `amp` 1.8, `lap` 0.18 (0.178 and 0.181 on the two models, after the weights were reversed), `focal` 20 to 24
    (a starting point, not a tuned value). `val/hf_power` is always logged (and `test/hf_power` by `rfid`): the reconstruction's power above 1/8 cycle per pixel
    over the image's, 1 = as much fine detail; it was 0.41 for `moe-token-vgg-2` and 0.44 for the width-192 all-flags run, that is, the fine bands are smoother
    than the images (and wrong in phase: their error is 75 to 85% of the images' power). `val/loss` does not include the loss, so runs stay comparable.
    Unmeasured so far: whether it helps. Ablation: the `c94ce7c2` recipe (width 192, 3 heads, MLP 3, `--rope --swiglu --rmsnorm --refine-width 16 --edge-weight 1`,
    `--epochs 25`, stopped after epoch 8 so the schedule matches) plus one of `--fft-weight 1.8 --fft-mode amp`, `--fft-weight 7`, `--fft-mode lap --fft-weight 0.18`,
    `--fft-mode focal --fft-weight 20`; read `val/hf_power`, PSNR/SSIM, `test/rfid` (backfill with `cli.py rfid`) against `c94ce7c2` at epoch 7, and repeat the winner with another seed.
  - `--rope --swiglu --rmsnorm`: 2D rotary position embedding on the patch tokens' attention (the latent tokens are not rotated; the learned
    absolute grid stays), SwiGLU MLPs of the same parameter count, and RMSNorm. The DiT has the same switches. `--rope` needs a head dim
    (`width / heads`) divisible by 4.
  - `--init` loads every tensor whose name and shape match and leaves the rest at their initial values (it prints the counts), so a flag
    that changes a shape (`--swiglu`, `--rmsnorm`) restarts those layers, and `--refine-width` only adds fresh ones.
  - `--moe-experts 2` (with the defaults `--moe-shared 1 --moe-top-k 1`: 3 experts, 1 shared): the MLPs of the transformer blocks after the first
    (`--moe-first-dense 1`, in `--moe-in both|encoder|decoder`) become a DeepSeekMoE-style layer of SwiGLU experts. The default expert size keeps
    the active parameters equal to the dense MLP's (`--moe-expert-mult`, 0 = 1 / (shared + top-k)), so the total grows to about 1.27x (22.2M -> 28.1M at
    width 384, depth 6). `--moe-routing token` (default): a softmax router, each token uses its top-k experts, plus a balance loss (`--moe-aux 0.01`,
    logged as `train/moe_balance` and `train/moe_imbalance`; `val/loss` is unchanged). All experts are evaluated and the unchosen ones multiplied by
    zero (static shapes, so it compiles): +23% compute (72.8 against 59.2 GFLOP per image at 256 px) and visibly slower. `--moe-impl auto` (default; `triton`
    forces it) runs the sparse Triton kernels of `zoo.kernels.gmm` (shared with `projects/gpt`) on CUDA with bf16 instead, which computes only the chosen experts; `dense` forces
    the masked path. The kernel path is checked on CPU against a plain-torch stand-in for the sorted-routing glue; its parity with the masked path on the GPU is
    `projects/dit/tests/test_moe.py` (`uv run --group dit pytest projects/dit/tests/test_moe.py`), which had not been run on a GPU when this was written.
    `--moe-routing expert` (expert choice): each expert takes its best `top-k * n / experts` tokens of each sequence, so only those are computed
    (59.2 GFLOP, the same as dense), the load is even by construction and there is no balance loss; a token may be taken by no routed expert, and
    the shared one covers it. Both are checked against per-token / per-expert reference loops on CPU.
  - **Speed.** `cli.py bench` takes the same model flags as `ae` and times the tokenizer's training step (forward, backward, L1, edge and balance losses; no
    LPIPS, optimizer or data unless `--full`) under `--variants dense token-triton token-dense expert`, with peak memory, appending a row per variant to `--out` (`<runs>/dit-ae/bench.csv`; nothing goes to W&B); `--profile` lists each variant's most expensive CUDA
    kernels. It needs a free GPU (it refuses to start when another process holds more than half of it). Measured on an RTX 5070 Ti, batch 128, 256 px,
    width 384 / depth 6 / 6 heads / MLP ratio 4 (ms per step of the network alone, no LPIPS or optimizer): dense 176, token-triton 189, token-dense 207,
    expert 226, so the experts cost +7% with the Triton kernels. Do not compare W&B steps/s across model sizes: the runs of the flag ablations (base 10.7, + refine 8.9,
    + edge 8.1, + rope/swiglu/rmsnorm 7.9 steps/s) are width 192, 3 heads, MLP ratio 3, about a quarter of the FLOPs of the width-384 MoE runs.
    The biggest MoE kernels were the weight-gradient ones (about 1 ms per call), which had one program per (expert, tile) looping over all of an expert's rows, 48 to 96 programs
    on 70 SMs with 2 experts; `zoo.kernels.gmm` now splits the rows (`_splits`, about 4 programs per SM, 1 = unchanged with many experts): 3.5 -> 3.0 ms per layer forward+backward
    at these shapes (balanced routing), 4.0 -> 3.0 ms with 80/20 routing, and 199 -> 189 ms per step of the network.
  None of these has been measured on the faces data yet: compare them on `val/loss`, `val/edge` and `test/rfid` against a run without them.

Runs go to their own W&B project, `dit-ae` (local files in `<runs>/dit-ae/<run id>/`), apart from the DiT's `dit`.

- **rFID.** The test step also logs `test/rfid`: the Fréchet distance between Inception-v3 features of the test images and of their
  reconstructions (EMA weights, `evals/rfid.py`, torch-fidelity's Inception; its weights download on first use). It runs over the 1,467 test
  images only, so it is biased upwards and noisy: compare runs with each other, not with published rFIDs. `cli.py rfid` scores runs that
  were trained before it existed (their best checkpoint, or `--last`; all `ae` runs, or `--runs <ids>`): it writes `<run dir>/rfid.json`
  and one row per run into `--out` (`<runs>/dit-ae/rfid.csv`), adds the scores to the run's W&B summary only with `--wandb`, and skips diverged (non-finite) runs.
- **Pixel cache.** `cli.py images --size 256` decodes and resizes every image once into `data/afhq_v2/pixels/256/pixels.npy` (uint8,
  3.1 GB at 256 px, 12.4 GB at 512; rows in the order of `index.parquet`). `ae` uses the cache for its `--size` when it exists, as a
  memory-mapped array read a batch at a time with no loader workers; without one it decodes the PNGs every epoch and says so. Build one
  cache per size you train at; `--force` rebuilds it.

```sh
uv run --group dit projects/dit/cli.py images --size 256                          # once: the pixel cache
uv run --group dit projects/dit/cli.py ae --dev --no-compile --max-steps 5       # smoke test: nothing kept
uv run --group dit projects/dit/cli.py ae --name base                             # 256 px, 50 epochs
uv run --group dit projects/dit/cli.py ae --init <ckpt> --size 512 --epochs 10 --lr 5e-5 --name 512   # adapt to 512 px
uv run --group dit projects/dit/cli.py ae --init <ckpt> --train decoder-head --gan-weight 0.05 --lr 5e-5 --epochs 5 --name gan
```

Not done yet: no `encode`-only command, and the tokens are not spatial (see below).

### Recurrent patch reads (`ae --num-reads`)

`--num-reads 0` (default, including older checkpoints) runs joint attention over patches and latents. With `--num-reads 2 --depth 6`,
the encoder uses latent queries to read the same positioned patch embeddings in blocks 1 and 4, with two latent self-attention
blocks after each read. The two reads have separate weights. The decoder runs four code-only blocks, writes to positioned patch
queries by cross-attention, then runs one patch self-attention block before the RGB head. Only the bottleneck codes pass between
encoder and decoder. `--rope` rotates spatial keys on reads and spatial queries on the write.

```sh
args=(--dataset afhq_v2 --size 256 --epochs 10 --lr 2e-3 --min-lr-ratio 0.1 --muon-lr 2e-2 --optimizer muon
      --width 128 --heads 2 --depth 6 --mlp-ratio 3 --num-tokens 128 --quantizer fsq --rope --swiglu --rmsnorm
      --refine-width 16 --refine-layers 3 --lpips-net none --batch-size 16)
uv run --group dit projects/dit/cli.py ae "${args[@]}" --num-reads 2 --name afhq-read2
```

In bash or zsh, append `--no-compile` for eager execution on Mac. Compare `--num-reads 0` (joint), `1` (single read) and `2`
at the same batch size and seed. Measure time to the same `val/psnr` and inspect `val/recon`. On CUDA, time the full step without
data loading or logging with `uv run --group dit projects/dit/cli.py bench "${args[@]}" --variants dense --full --num-reads 2`.
The 128-code example is for reconstruction; use a square token count for the downstream DiT.

### Metal attention on Apple Silicon

Use the `args` array above and start a new run with:

```sh
uv run --group dit projects/dit/cli.py ae "${args[@]}" --num-reads 2 --attn-impl metal --no-compile --name recurrent-2-metal
```

`--attn-impl metal` uses `torch.mps.compile_shader` for self-attention and both directions of cross-attention. It compiles once
per dtype and key length, independently of `torch.compile`. The kernels require 64 channels per head, a multiple of 8 queries,
64/128/256/384 keys and fp32, bf16 or fp16 inputs. Other shapes and devices use PyTorch SDPA (also the default, `--attn-impl sdpa`).
No checkpoint weights change. The kernels (`zoo.kernels.mps.attention`) fuse the two forward products and softmax and implement backward with separate
query and key/value passes. They save fp32 probabilities for backward, so attention memory still grows quadratically.

Isolated forward + backward, M3 Pro, PyTorch 2.15, bf16, batch 16, two heads of width 64, eager, median of five synchronized
groups of 20 calls after warmup (ms per call, with the tokenizer's packed input layouts and output reshape):

| Queries × keys | SDPA | Metal |
| --- | ---: | ---: |
| 128 × 128 (latents) | 0.875 | 0.259 |
| 128 × 256 (read) | 1.252 | 0.493 |
| 256 × 128 (write) | 1.221 | 0.433 |
| 256 × 256 (patches) | 2.038 | 0.889 |
| 384 × 384 (joint) | 3.955 | 2.139 |

These timings exclude projections, RoPE, losses and the optimizer. Measure whole-run throughput separately.
From the repo root, `uv run pytest tests/test_mps_attention.py` checks outputs and Q/K/V gradients against CPU fp32 SDPA.

### Faster TiTok training on MPS

For the 256 px, width-128, two-read recipe above, start with:

```sh
uv run --group dit projects/dit/cli.py ae "${args[@]}" --num-reads 2 --attn-impl metal \
    --mps-kernels auto --no-compile --name recurrent-2-mps
```

`--mps-kernels` controls the eager Apple Silicon optimizations independently of attention. Use `--no-compile` on MPS;
Metal compiles the shaders on first use. The default `off` also applies to old runs. The modes share checkpoint keys,
and CPU and CUDA keep their existing implementations.

- `auto` uses channels-last decoder features, PyTorch convolutions, fused PixelShuffle + SiLU (including the inverse
  permutation in backward), packed SwiGLU with separate optimizer parameters, 128-wide RMSNorm with optional residual
  addition, 64-wide RoPE, cached FSQ bounds and a mixed-layout RGB L1 loss. With batched Muon, 128×128, 128×256 and
  128×384 matrices and their transposes use a tiled Newton–Schulz iteration that skips the redundant half of symmetric
  products. Unsupported shapes use PyTorch. BF16 accumulation order can change rounding, including in the optimizer.
- `fused` also runs the 16-channel decoder's 3×3 convolutions in Metal on aligned inputs. The upsampler writes activated
  subpixels directly; refinement fuses SiLU or the final RGB residual. Backward uses the activation shader and MPS
  convolution gradients. Other widths use the `auto` path. The extra fusion was slightly slower here.

M3 Pro, PyTorch 2.15, BF16 autocast, batch 16, synthetic 256×256 inputs with the same weights and nonzero refinement head.
Median of five synchronized groups of eight evaluations after warmup:

| `--attn-impl` | `--mps-kernels` | Forward + L1 + backward |
| --- | --- | ---: |
| sdpa | off | 97.0 ms |
| metal | off | 89.6 ms |
| metal | auto | 56.0 ms |
| metal | fused | 58.9 ms |

This excludes input processing, optimizer, EMA and logging. Separately, the five Newton–Schulz iterations on this model's
four matrix stacks took 4.3 ms with batched PyTorch and 2.8 ms with Metal. Run
`uv run --group dit pytest projects/dit/tests/test_mps_kernels.py` for forward, gradient and fallback checks, and `uv run pytest tests/test_mps_muon.py` for the optimizer's math.

### Training the DiT on our tokenizer

```sh
uv run --group dit projects/dit/cli.py prepare --vae runs/dit-ae/<run>/checkpoints/<best>.ckpt --size 256   # encode once (EMA weights, fp32)
uv run --group dit projects/dit/cli.py train --vae runs/dit-ae/<run>/checkpoints/<best>.ckpt --sizes 256 --cond class
```

`--vae` takes the path of an `ae` checkpoint in place of a Hub id. The tokens (`num_tokens` x `latent_dim`, 256 x 16) are cached as a
`latent_dim` x 16 x 16 grid (`meta.json` says `"layout": "tokens"`), so the loaders and the DiT's patch-1 tokenisation are unchanged; the
cache lives in `latents/ae-<run id>-<checkpoint>[-<size>]`. Because a tokenizer's token order is not an image layout, `train` switches
on `--learned-pos` (position embeddings learned from a sin-cos start) and refuses `--rope` and several `--sizes` (the token count is
fixed, so one resolution). Sampling decodes with the tokenizer (EMA weights); the DiT checkpoint stores its path, not its weights, so keep
the `ae` run directory. Checked on CPU with the real checkpoint (25.2 dB on real test images through the cache's encode/decode) and a
small cache; not trained on the full data yet.

## Faces: CelebA-HQ + FFHQ (`faces`)

`cli.py faces` writes one image folder, `data/faces_256/<split>/<celeba_hq|ffhq>/*.png` (256 px PNGs, about 100,000 images), from
`data/celeba_hq` (30,000 JPGs at 1024 px, resized, antialiased; its own split: 28,000 train, 2,000 test) and `data/ffhq_256`
(70,000 images in parquet shards; the last `--ffhq-test` = 2,000 are the test split, the rest train). The classes are the two sources.
It is the layout the other commands read, so every one that touches images takes `--dataset faces_256` (default `afhq_v2`): `images`
(pixel cache), `ae`, `prepare`, `train`. Latent and pixel caches live under `data/faces_256/`. The tagger and the `mirror` command
are AFHQ-only.

```sh
uv run --group dit projects/dit/cli.py faces                                         # once: about 15 GB of PNGs
uv run --group dit projects/dit/cli.py images --dataset faces_256 --size 256         # the tokenizer's pixel cache (about 20 GB)
uv run --group dit projects/dit/cli.py ae --dataset faces_256 --name faces ...       # train the tokenizer on faces
uv run --group dit projects/dit/cli.py prepare --dataset faces_256 --vae <ae ckpt> --size 256
uv run --group dit projects/dit/cli.py train --dataset faces_256 --vae <ae ckpt> --sizes 256 --cond none
```

`--cond none` is the natural choice for faces (a "class" is only the source dataset); `--cond class` conditions on it.

## Notes

- DC-AE is deterministic (no posterior to sample). Latents are standardized per channel with the train split's statistics.  `prepare` encodes in bf16 (`--dtype`) and prints the first batch's reconstruction PSNR as a check.
- The `-diffusers` repo holds the same weights as the `efficientvit`-format one, in the layout `diffusers.AutoencoderDC` loads.
- Mirrors: not used for now. `prepare --mirror encode` also encodes each flipped image (twice the time) and `train --flip` then trains on them at random; a flipped latent is not a substitute, since the decoder is not flip-symmetric (flipped latents reconstruct at about 18 dB against 28 dB for the exact mirror, `assets/mirror_flip.png`, made by `cli.py mirror`). A cache keeps the mirror mode it was started with (`--force` to change it).
- Encoding speed: the encoder is the slow part of `prepare`; `--compile` fuses its normalisations (a minute to compile), not yet timed on the GPU.
- `prepare` encodes the images in a fixed shuffled order (so any prefix has the right mix of classes and splits) and records how many are done in `meta.json`; each run continues from there, and an interrupted one resumes. `train` uses the images encoded so far. `--force` starts over with a new cache.
- Splits: val is 500 images (at most a tenth of the train images cached so far) carved from train (seeded), test is AFHQv2's own test split.
- A checkpoint holds the DiT and the latent statistics, not the autoencoder: `sample` and the logged grids load it from `--vae` (the Hugging Face cache).
- Flow time runs from t=0 (noise) to t=1 (data); training times are logit-normal by default, validation times are uniform with fixed noise.

`cli.py mirror` writes the exact-versus-flipped mirror comparison to `assets/mirror_flip.png`.
