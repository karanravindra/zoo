# fastdocling

A test bench for drafter models that speed up granite-docling (default: `granite-docling-v2-500m`; the 258M still works) with speculative decoding, mainly on Apple silicon (MLX),
and on vLLM where the method allows. A drafter proposes `k` tokens, the target checks them all in one forward pass, and the
longest matching prefix is kept (plus one free token), so the output is identical to plain greedy decoding.

| | |
| --- | --- |
| Target | `ibm-granite/granite-docling-v2-500m` (SigLIP2-base + a 28-layer, 1024-wide Granite 4.0 350M, DocLang output, a density router that picks 64 or 256 image tokens per tile), frozen. `--target ibm-granite/granite-docling-258M` (Idefics3, DocTags) also works, with its own `--out`/`--data` (builds in `distill`; the 500M's are in `distill_v2`) |
| W&B project | `fastdocling`, group = the drafter's name |
| Data | self-distilled DocLang in `DATA_ROOT/fastdocling/distill_v2/current/` (page PNG bytes + the target's greedy token ids + the image route it ran on) |
| Local run files | `<RUNS_ROOT>/fastdocling/<run id>/` |
| Extra dependencies | none in the project env. `prepare` runs `generate.py` in its own uv env (`vllm`, Linux GPU), because current vLLM pins an older torch than the project |

```
uv run projects/fastdocling/cli.py prepare                    # target generates DocLang for n_pages pages (vLLM)
uv run projects/fastdocling/cli.py prepare --backend hf --n-tokens 2000000 --prompt "<doclang> [<ocr>]" --shard-size 25   # no GPU: HF on MPS, text-only, stops at ~2M response tokens
uv run projects/fastdocling/cli.py train --drafter dflash --k 8 --n-layers 2   # train a drafter on the frozen target's hidden states
```

| Command | What it does |
| --- | --- |
| `prepare` | Runs `generate.py` (own env, first run installs vLLM). Greedy-decodes pages from `--dataset` (default DocLayNet-v1.2; check `--image-column`) with the target in vLLM, in shards of 500. On v2 it first runs the density router per page and stores the choice (`fine`); training and `bench` replay it, so the drafter sees the target's real image tokens. `--backend hf` runs `generate_hf.py` in the project env (plain transformers, MPS/CPU/CUDA, batch `--batch-size`, about 210 tok/s on an M-series Mac, about 13 h per 10M tokens); `--n-tokens` stops after the first shard that reaches that many response tokens; `--prompt` overrides the task prompt (v2: `<doclang> [<ocr>]` for text only; training and `bench` take the same `--prompt`); `--shard-size` sets pages per shard. `mlx-vlm` was tried and was not faster (145 tok/s one page at a time; its batched path hung). |
| `train` | Trains `--drafter` on target hidden states over those sequences. Logs `train/loss`, `val/loss`, `val/acc@1..k` and `val/accept_len`; checkpoints the best by `val/accept_len`. |

`val/accept_len` is the mean number of draft tokens accepted per target pass, teacher-forced over every response position
(so tokens per pass is that + 1). It is the quantity the checkpoint is chosen on, and the one to compare drafters by before timing them.

`prepare` stages the parquet shards and a manifest of the target and generation settings, then switches `current`
when the build is ready. Training and benchmarks use that build. Legacy flat shard directories remain readable.
Old builds stay on disk so active readers can finish. Training truncates responses at `--max-len` and drops pages
with fewer than two response tokens after truncation.

## Drafters

Each is one file in `drafters/` registered with `@register("name")`; `--drafter name` picks it. All share `TrainConfig`'s knobs
(`k`, `n_layers`, `feature_layers`, ...) and read what they need.

| Name | Status | Idea |
| --- | --- | --- |
| `mtp` | done | `k` independent heads on the target's final state + the next token's embedding; the frozen LM head is shared. |
| `eagle3` | done | One decoder layer over fused low/mid/high target features (`--feature-layers`) plus the next token's embedding, unrolled `k` steps on its own hidden states (training-time test). `--n-layers` is unused. |
| `dflash` | done; the one to train for the 500M | Block-diffusion drafting (arXiv 2602.06036): anchor + `k` mask tokens in one pass, target features injected as keys/values in every layer, position-weighted loss, random anchors per page. `--n-layers` is the depth. |
| `dspark` | done | DFlash backbone + a low-rank previous-token (Markov) head + a confidence head, trained with CE + TV + confidence loss (arXiv 2607.05147). `--markov-rank` sets the head size (most of its parameters). The confidence scheduler is not implemented yet. |
| `eagle`, `dflash2` | planned | DFlash 2 exists only as a blog post and model cards; its training objective is unpublished. |

To add one: subclass `Drafter` (`drafters/base.py`), implement `forward(feats) -> DraftOut` (loss + per-offset matches) and
`propose(...)`, decorate it. `Features` gives you the target's hidden states, final state, token ids, response mask and
embedding; `shifted_targets` and `chunked_ce` do the 100k-vocab bookkeeping.

Notes:
- 500M specifics: Granite scales input embeddings by 12 and divides logits by 4; `ScaledEmbedding` (module.py) folds both into the embedding the drafters get. A batch takes one image route (`tile_fine_mask`), so `RouteBatches` builds single-route batches (single device). A page is 340-1700 prompt tokens on the coarse route and 1300-6500 on the fine one, hence `--max-len` 6144; a page whose prompt alone exceeds it is dropped with a warning.
- The bar to beat: the checkpoint's own 3 MTP heads average 3.0 tokens per pass (`val/accept_len` ~2.0) and give IBM's 18.5 vs 14.2 pages/s on an H100. `vllm-bench` measures that setup (`--specs mtp`) as the reference; our `bench` reports batch-1 speed-up ratios on the HF target, not pages/s. "Flash" in IBM's naming is a watsonx edition whose mechanism is unpublished; this bench is the open attempt at the same thing.
- DFlash layers at width 1024 are ~11M parameters each (the target's whole decoder layer is ~9M): start at `--n-layers` 1-2, `--k` 8 or more (`sweeps/dflash.yaml`).
- The drafter at position t knows the target's state through t and the next token x[t+1] (the target's own, free after each
  verification), and proposes x[t+2..t+1+k]. Training includes the last prompt position, where drafting starts at inference.
- The target is held outside the LightningModule's parameters, so checkpoints, EMA and param stats cover the drafter only.
- `--compile` is off by default: the valid positions per batch change shape every step, which would recompile every step.
- vLLM's greedy output and HF's can differ in the last bits (bf16, kernels). A token that flips there costs a little acceptance, never correctness.

Files:
- `cli.py`: the one entry point. `generate.py` / `generate_hf.py`: the vLLM and plain-transformers workers `prepare` launches; `vllm_bench.py`: the worker `vllm-bench` launches (none is run by hand).
- `config.py`: `PrepareConfig`, `TrainConfig`, `BenchConfig`, `VllmBenchConfig`. `data.py`: `DistillData`. `pages.py`: the shard format and the benchmark pages, shared with the workers. `bench.py`: the `bench` command's timing.
- `module.py`: `LitDrafter`. `drafters/`: the interface, the registry and one file per method.
- `sweeps/drafters.yaml`: method x `k` x `n_layers` (for `mtp`). `sweeps/eagle3.yaml`: `k` x `lr`. `sweeps/dflash.yaml`: `k` x `n_layers`.
- `tests/`: `./test.sh fastdocling` from the repo root (CPU, no downloads).

## Benchmark

```
uv run projects/fastdocling/cli.py bench <ckpt> [<ckpt> ...] [--tasks val chart formula code] [--n-pages 20] [--k 4]
uv run projects/fastdocling/cli.py bench <ckpt> ... --dtype float32 --tasks val --n-pages 5   # exactness check
```

Both benchmarks write JSON, one record per task and method or setting (`--out`, default `DATA_ROOT/fastdocling/bench.json` and
`vllm_bench.json`); neither starts a W&B run.

Batch-1 greedy decoding on the HF target with a KV cache (latency), plain decoding as the baseline and each drafter proposing `k`
tokens per verification pass. Reports tokens per target pass, decode tokens/s, speed-up (a throughput ratio, for decode only and
end to end) and the share of pages whose output equals plain greedy. Drafters decode with their cached path (`propose_cached`).
- `val`: held-out DocLayNet pages (the first `val_pages` of the prepared shards), the training distribution.
- `chart`, `formula`, `code`: out of domain, from SynthChartNet / SynthFormulaNet / SynthCodeNet with the target's own prompts (v2: `<doclang> [<picture>]` (a guess, the card lists no chart task), `[<formula>]`, `[<code>]`; 258M: "Convert chart to table." etc.): different images and a different output syntax. The router runs per page before timing, as deployed, and is not in the timings.
- Exactness: in float32 speculative output is token-for-token identical to plain greedy (checked), in bf16 it is not, because a
  (k+1)-token verification pass does not give bit-identical logits to one token at a time and near-ties flip. The `exact` column
  in a bf16 run measures that numerical drift, not a bug.

`vllm-bench` measures the target's throughput in vLLM on the same pages (own uv env, like `prepare`; v2 needs the vLLM nightly and `transformers==5.23.0` per its model card, set in the script header): plain decoding, vLLM's built-in n-gram drafter and the checkpoint's MTP heads. Untested so far: the v2 vLLM path (`prepare`, `vllm-bench`) is written from the model card and has not been run. None of the four drafters runs in vLLM here: vLLM main has `eagle3`, `dflash` and `dspark` methods, but its
Idefics3 class (granite-docling) does not expose the target hidden states they read, our checkpoints are not in its drafter formats,
`mtp` has no method for a custom head, and DSpark has per-model paths with none for a Llama text model. That is from vLLM's docs and
source, not from running them.

To come: the `dspark` confidence scheduler and its calibration (they need `bench`'s wall-clock numbers), the MLX loop + `export`, and a vLLM export for the EAGLE family.
