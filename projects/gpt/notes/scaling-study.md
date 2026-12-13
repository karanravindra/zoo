# Scaling study (2026-12-13)

Aspect 64 (dim = 64·L), L=4-12 (8M-126M params), FineWeb-Edu-5B, vocab 16,384, block 2048 + doc mask, batch 16,384 tokens, AdamW (wd 0.1, β2 0.95, clip 1), EMA 0.999, no warmup, LR = 2e-3 × mult × 256/dim, one RTX 5070 Ti. Recipe: constant-LR trunk to 16 tokens/param, then a 20% linear cooldown (`sweeps/lr.sh`). 50 runs in W&B project `gpt`, ~21 GPU-hours. Per-run table: `/mnt/ai/zoo/nvfp4/scratch/analysis/runs_summary.csv` (outside the repo). `figures.py` redraws the figures and prints the result, recipe and eval tables (`uv run --group gpt projects/gpt/notes/figures.py`).

| W&B group | runs | cells |
|---|---|---|
| `shapes` | 5 | L=1, 2, 4, 6, 8; constant LR ×1.0 |
| `anneal` | 5 | the same with a cosine decay |
| `lr` | 26 | trunk + cooldown pairs: L=6 at ×0.25-1.0 (two replicates at ×0.5), L=8 at ×0.35-1.0, L=10 and 12 at ×0.65 in fp8 |
| `tpp` | 14 | trunk + cooldown pairs, ×0.7: L=4 at 5/10/20/40 tokens/param, L=6 at 5/10/40 (its 20 is in `lr`) |

## Result
Val loss after the cooldown, 20 tokens/param:

| L | params | tokens | val loss (nats/token) | val bpb | gain per param doubling | gain per 10x FLOPs | LR mult |
|---|---|---|---|---|---|---|---|
| 4 | 8.4M | 0.16B | 3.814 | 1.329 |  |  | 0.7 (untuned) |
| 6 | 20.5M | 0.41B | 3.421 | 1.192 | 0.31 | 0.51 | 0.7 (0.5 ties) |
| 8 | 42.0M | 0.84B | 3.163 | 1.102 | 0.25 | 0.42 | 0.7 |
| 10 | 76.0M | 1.52B | 2.991 | 1.041 | 0.20 | 0.34 | 0.65, fp8 |
| 12 | 125.8M | 2.51B | 2.850 | 0.992 | 0.19 | 0.33 | 0.65, fp8 |

A law with an irreducible-loss term, fitted on L=4-10, predicts L=12 within 0.014, but E is not identified (0-1.6 fit equally): don't extrapolate optima from it.

## Learnings

### Tokens/param
20 is data-heavy: at equal FLOPs the best size trains ~6.4-7.0 tokens/param. 20 costs ~0.04 loss (~1.2× compute), less once the cooldown is added (it favours the longer run by ~0.01-0.02). At equal loss, bigger models also score ~1 pt higher per param doubling downstream (suggestive). Keep 20+ when inference cost matters.

![Val loss above the best size at equal FLOPs, by tokens per parameter](assets/isoflop.png)

### Cooldown
Net gain ≈ 0.024·log2(cooldown steps / 1,830), whatever the model size (fit on the 8 cooldowns of 2,000+ steps, residual 0.003). Below ~1.8k steps it costs loss, which is why cosine loses to constant LR at L=1-2. Cosine ≈ cooldown at equal LR (≤0.014). Tuned LR + cooldown beats constant LR by 0.08-0.11.

![Net val-loss gain of the cooldown against its length in steps](assets/cooldown.png)

Val loss by recipe, 20 tokens/param:

| L | steps | constant x1.0 | cosine x1.0 | cooldown x1.0 | cooldown, tuned LR | constant minus tuned |
|---|---|---|---|---|---|---|
| 1 | 1,250 | 5.364 | 5.559 | - | - | - |
| 2 | 3,000 | 4.915 | 5.012 | - | - | - |
| 4 | 10,000 | 3.893 | 3.899 | - | 3.814 | 0.080 |
| 6 | 24,750 | 3.511 | 3.475 | 3.461 | 3.421 | 0.091 |
| 8 | 51,000 | 3.274 | 3.193 | 3.197 | 3.163 | 0.111 |

### LR
×0.7 of the 1/width rule is best or tied at L=6 and L=8: ×0.5 costs ≤0.013, ×1.0 costs 0.034-0.041. Choose it on the annealed loss: at L=8 the trunk is flat over ×0.35-0.7 while the annealed loss varies by 0.02. Optimum ∝ width^-p with p ≈ 0.5-1 (0.65 central, the rule assumes 1; two sizes only). L=10/12 ran ×0.65 and probably want ×0.75-0.85 (~0.01-0.02 loss).

![Val loss by LR multiplier at L=6 and L=8, trunk and annealed](assets/lr.png)

### fp8
`--fp8 tensorwise` has no detectable quality cost: at L=6 it is +0.004-0.008 loss against a bf16 seed gap of 0.004, and L=10/12 sit within 0.014 of the fitted law. Use it when the measured speedup is ≥ 1.15×. FP4 is shelved (behind fp8 up to width 1024; revisit at width ≥ 1536).

| L | steps/s, bf16 → fp8 | speedup | TFLOP/s | memory (MiB) | run at 20 tokens/param |
|---|---|---|---|---|---|
| 8 | 12.14 → 14.86 | 1.22× | 70.1 → 85.8 | 4,793 → 4,089 | 1.2 h → 1.0 h |
| 10 | 7.15 → 9.19 | 1.28× | 71.9 → 92.3 | 7,975 → 6,381 | 3.6 h → 2.8 h |
| 12 | 4.62 → 6.31 | 1.37× | 74.2 → 101.5 | 11,405 → 9,367 | 9.2 h → 6.8 h |

### Evals
Sweeps default to `EVAL=quick` (the first N items, not logged to W&B: HellaSwag 0.38 quick vs 0.28 full). Use `EVAL=full` or `cli.py eval <run>` for anything compared; it logs `eval/<task>/<metric>`. Final models, sorted by how well the task separates the 44 scored runs (separation = score change over their bpb range ÷ scatter around the trend; z = L=12 above chance):

| task | chance | L=4 | L=6 | L=8 | L=10 | L=12 | z at L=12 | separation (44 runs) |
|---|---|---|---|---|---|---|---|---|
| wikitext (bpb, lower is better) | - | 1.463 | 1.332 | 1.240 | 1.164 | 1.125 | - | 100 |
| CBT common nouns | 0.100 | 0.600 | 0.685 | 0.764 | 0.790 | 0.830 | 61.5 | 30 |
| LAMBADA | 0.000 | 0.100 | 0.155 | 0.192 | 0.217 | 0.252 | 41.7 | 22 |
| pg19 (bpb, lower is better) | - | 1.778 | 1.699 | 1.580 | 1.487 | 1.507 | - | 21 |
| BLiMP | 0.500 | 0.677 | 0.725 | 0.766 | 0.781 | 0.798 | 192.5 | 20 |
| LAMA | 0.102 | 0.336 | 0.376 | 0.449 | 0.497 | 0.539 | 56.2 | 19 |
| CBT named entities | 0.100 | 0.557 | 0.658 | 0.691 | 0.717 | 0.756 | 48.3 | 18 |
| ARC-easy | 0.250 | 0.340 | 0.356 | 0.401 | 0.429 | 0.442 | 18.8 | 12 |
| SciQ | 0.250 | 0.547 | 0.599 | 0.608 | 0.653 | 0.695 | 30.6 | 10 |
| MMLU | 0.250 | 0.236 | 0.242 | 0.253 | 0.251 | 0.256 | 1.6 | 9 |
| PIQA | 0.500 | 0.542 | 0.559 | 0.578 | 0.596 | 0.599 | 8.7 | 8 |
| StoryCloze | 0.500 | 0.507 | 0.518 | 0.532 | 0.540 | 0.557 | 5.0 | 6 |
| HellaSwag | 0.250 | 0.270 | 0.272 | 0.282 | 0.294 | 0.314 | 13.9 | 5 |
| ARC-challenge | 0.250 | 0.217 | 0.218 | 0.229 | 0.245 | 0.238 | -1.0 | 4 |
| COPA | 0.500 | 0.544 | 0.548 | 0.562 | 0.592 | 0.606 | 4.9 | 3 |
| WinoGrande | 0.500 | 0.515 | 0.511 | 0.509 | 0.503 | 0.539 | 2.8 | 1 |

Informative: separation ≥ 10, except pg19, which is noisy (residual sd 0.017; L=10 is a −2.9 sd outlier 0.05 bpb below the trend, L=12 is on it). MMLU and ARC-challenge are at chance. Ignore accuracy gaps under 0.01-0.02. BLiMP gains concentrate in anaphor agreement (0.67 → 0.98), NPI licensing (0.53 → 0.74) and island effects (0.45 → 0.64); irregular forms is flat (0.90 → 0.88). The 6 `synth_*` tasks are unscored (sets not built for this tokenizer).

### Context
Scale helps equally at every position ≥ 64, and long context (128 → 1024+) is worth ~0.039 bpb at every size: size does not improve context use here.

![Val bits per byte by token position, by size](assets/context.png)

### Stability
No divergence or validation regression in 50 runs.

## Open
Untested: seeds beyond one L=6 pair, LR at L=4 and L≥10, bf16 at L≥10, batch size, weight decay, β2, LR at other tokens/param (the tpp sweep used ×0.7).
Proposed, not run (cheapest first): equal-FLOPs check at 1.46e17 (L=8 at 10 tokens/param, L=10 at 3, against L=6 at 40: 3.329); L=10 at ×0.85; cooldown fraction at L=6 (10/30/40%).
