# TiTok training compute on Mac

## Where do the MACs go?

### Takeaway
Estimated **82.92 GMAC per batch of 16** including Muon's matrix iterations. Attention mixing accounts for 26.2%; the two pixel heads together cost nearly as much (25.3%). These are arithmetic estimates, not MPS timings.

### Cited Findings
- With 256² RGB, patch 16, 128 FSQ slots, no registers or MoE, both stacks process 384 positions through six blocks each before slicing. Default FSQ has six channels and 64,000 possible codes. Default spatial width **16** and requested refine width 16 activate **both** heads. [Config](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/config.py#L120-L178) · [Encoder](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L304-L324) · [Decoder and FSQ wiring](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L354-L429)
- For width D=128, two 64-wide heads, ratio 3, SwiGLU hidden H=256 after rounding. Per block forward: 4ND² projections, 3NDH MLP, 2N²D attention (QKᵀ and AV, both heads combined). [Block](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L259-L283) · [SwiGLU](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L44-L50)
- Spatial: 16²×128×16 stem, four 3×3 16→64 convolutions at sides 16/32/64/128 followed by shuffle, then 256²×9×16×3 RGB. The last upsampling convolution alone costs 151.0 MMAC/image. Refine adds 256²×9×(48+256+48); Mac uses ordinary residual convolutions. [Heads](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L327-L396)
- Muon takes five matrices/block; AdamW handles the rest. Each of five Newton–Schulz iterations costs 2m²n+m³ per matrix (m=128, n/D=3,1,2,2,2), hence 12×5×25×128³ MAC per update. [Selection](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L502-L521) · [Optimizer](https://github.com/karanravindra/zoo/blob/904f73e/src/zoo/training/optim.py#L64-L112)

### Inferences
Count one multiply-accumulate as one MAC. Estimate forward + input and weight gradients as 3× forward (2× for patch embedding since input pixels need no gradients). Assume all weights trained, one update/batch, no LPIPS or GAN. [Training step](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L589-L633)

| Component | Forward MMAC/image | Training GMAC/batch | Share |
|---|---:|---:|---:|
| Patch embedding + two FSQ projections | 25.36 | 0.815 | 1.0% |
| QKV + output projections | 301.99 | 14.496 | 17.5% |
| SwiGLU | 452.98 | 21.743 | 26.2% |
| QKᵀ + AV | 452.98 | 21.743 | 26.2% |
| Spatial decoder | 229.38 | 11.010 | 13.3% |
| Residual refine | 207.62 | 9.966 | 12.0% |
| Muon | — | 3.146 | 3.8% |
| Total | 1,670.32 | 82.918 | 100% |

### Gaps
Excludes elementwise work (including RMSNorm, RoPE, FSQ, softmax, losses, AdamW), kernel launches, transfers and any attention recomputation. No training or profiling performed.

## What would windows or fewer tokens save?

### Takeaway
Global latents limit ideal 4×4 window savings to **10.9% of step MACs**. Removing refine saves slightly more with an existing flag. Reducing patch count has the largest arithmetic leverage here.

### Cited Findings
- The current block calls unmasked dense SDPA. Patch positions have 2D RoPE; latent positions have identity rotation. Encoder keeps only final latent rows; decoder keeps only final patch rows. [Attention](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L276-L283) · [RoPE](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L53-L70) · [Slices](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L316-L324) · [Decoder](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L382-L396)

### Inferences
- For P=256 patches and K=128 globally connected latents, nonoverlapping 4×4 patch windows retain P×16 + 2PK + K² = **86,016 of 147,456** pairs per head. Only patch→patch shrinks. Skipping all excluded pairs saves 41.7% of mixing, 20% of transformer MACs, 9.06 GMAC/step. A dense mask can still compute every pair. A true sliding neighborhood clipped at borders has slightly fewer pairs.
- Hypothetical implementation: project and rotate once, group patch queries by window against local patches plus all latent keys/values in **one softmax**, and run global latent queries once against all keys/values. Replicating latent queries per window wastes work; packing K/V and extra dispatch may erase gains.

| Independent change from baseline | GMAC/step incl. Muon | Saved |
|---|---:|---:|
| Ideal windows in all 12 blocks | 73.86 | 10.9% |
| K=96 / 64 / 32, dense | 76.42 / 70.23 / 64.34 | 7.8 / 15.3 / 22.4% |
| K=64 + ideal windows | 61.17 | 26.2% |
| Patch 32, K=128, dense | 48.50 | 41.5% |
| Refine layers 2 / refine width 0 | 75.67 / 72.95 | 8.7 / 12.0% |
| Spatial width 0, retain refine | 73.12 | 11.8% |

- K reductions shrink nominal fixed-width FSQ payload from 2,048 bits to 1,536 / 1,024 / 512 bits. Patch 32 preserves payload but compresses 3,072 RGB values into 128 features per patch; N falls to 192. Patch embedding MACs stay constant; spatial gains an 8² stage. [Patch and head construction](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L304-L351)
- Same-function alternative: in each stack's last block compute K/V for everyone but Q, attention outputs, output projection and MLP only for retained rows. Across both blocks skip 384 queries, saving 384×(2D²+2ND+3DH) = 88.08 MMAC/image, ~5.1% of step MACs. Requires splitting fused QKV and preserving the correct RoPE row slices. [Block and encoder](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L276-L324) · [Decoder](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L382-L396)

### Gaps
Reconstruction quality and MPS throughput for these alternatives are unmeasured. Windowing and last-block query pruning require code changes.
