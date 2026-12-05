# GPT

A Llama-style language model (pre-norm RMSNorm, rotary embeddings, SwiGLU, bias-free linears, tied embeddings by default: `--no-tie-embeddings` gives the output projection its own matrix, `--input-proj` adds a dim x dim linear after the embedding lookup),
pretrained on a token corpus. It starts on TinyStories (about 5.9M parameters with the defaults) and is built to scale to
FineWeb-Edu: the corpus is stored as token shards, and SFT, DPO and GRPO will be further stages of this project, each
starting from the previous stage's checkpoint.

| | |
| --- | --- |
| W&B project | `gpt`, group `pretrain` (later `sft`, `dpo`, `grpo`) |
| Data | `<DATA_ROOT>/gpt/<dataset>/current/`: `tokenizer.json` and `train/`, `validation/` token shards |
| Local run files | `<RUNS_ROOT>/gpt/<run id>/` |
| Extra dependencies | none |

```
uv run projects/gpt/cli.py prepare                       # download, train the tokenizer, write token shards
uv run projects/gpt/cli.py mix                           # a prepared corpus plus English Wikipedia (WikiText-103's validation and test articles left out)
uv run projects/gpt/cli.py pretrain                      # pretrain; --max-steps, --dim, --n-layers, --block-size, ...
uv run projects/gpt/cli.py sample --ckpt <checkpoint> --prompt "Once upon a time"
uv run projects/gpt/cli.py prepare-evals                 # download the evaluation sets (once)
uv run projects/gpt/cli.py eval runs/gpt/<run id>        # score a run: loss sets, grammar, zero-shot multiple choice (see "Evaluation")
uv run projects/gpt/cli.py fit-lr | fit-scaling | check-anneal | fit-shape | fit-optim   # analyse the scaling sweeps (see "Scaling laws" below)
```

`cli.py <command> --help` lists a command's flags. Defaults are `--compile` and `--precision bf16-mixed`;
`--no-compile` and `--precision 32-true` for a quick CPU check, `--wandb offline` for no network, `--dev` for a
throwaway run, `--ema 0` for no weight average. The defaults are a constant learning rate (after 200 warmup steps) and EMA 0.999.
The average warms up (its window is about a ninth of the steps so far until it reaches `1 / (1 - ema)` steps), so a short run is not
dominated by the initial weights.

| Command | What it does |
| --- | --- |
| `prepare` | Streams a dataset into temporary text shards, trains a byte-level BPE with gigatoken, encodes every shard and writes the token shards. `--dataset fineweb-edu` (default; the 10BT sample, 10,000 documents held out for validation, 32,768 tokens) or `fineweb-edu-4k` (the same text with a 4,096 vocabulary, its own corpus directory) or `tinystories`; `--max-docs` caps the training documents and `--max-tokens` the training tokens (about: it reads text until the rate measured on the tokenizer's documents reaches the count). |
| `describe` | Prints torch's environment (version, devices, dtype, threads), the model of the flags (`--dim`, `--n-layers`, `--ff-mult`, `--aspect`, `--block-size`, ... as `pretrain`), its parameter counts (and, for a mixture of experts, the active ones) and training FLOPs per token, the torchinfo summary of the network (as `pretrain` prints it, one level deeper: the attention and MLP of each block) and one forward pass on CPU. No corpus and no training: `--vocab-size` (4096 by default) stands in for the corpus's. |
| `pretrain` | Trains on the corpus. Takes the vocabulary and end-of-text id from it. Checkpoints the best by `val/loss`. `--aspect A` sizes the model by `--n-layers` alone (width = A x layers), `--max-flops C` trains to a compute budget (steps = C / (FLOPs per token x `--global-batch`), at most one pass over the corpus), `--tokens-per-param R` trains to R tokens per parameter instead (steps = R x parameters / `--global-batch`, capped the same way; the parameters are the total with the tied embedding, as the tokens-per-parameter figures below count them, and for a MoE the ones a token uses; not together with `--max-flops`), and `--lr-width-exp p` scales the peak LR by `(256 / width) ** p`, so one learning-rate rule covers a ladder of sizes. |
| `sample` | Continues a prompt from a checkpoint (the EMA weights when the run had `--ema`). `--temperature 0` is greedy; `--repetition-penalty` > 1 discourages tokens already in the text. The tokenizer comes from the checkpoint's corpus build, or from the dataset's current build when that build is not on this machine. |
| `fit-lr` | Scaling study, step 1: from the finished runs of a learning-rate sweep, the best peak LR at each width and one rule `LR*(width)`, with the flags to use it (`--steps 2500 5000` reads every run at those steps too: with a constant LR and an EMA a run's first k steps are a k-step run). |
| `fit-scaling` | Scaling study, step 2: on a ladder sweep, seed noise, IsoFLOP profiles, the law `L(N, D) = E + A N^-alpha + B D^-beta` with bootstrap error bars and the compute-optimal split, and held-out checks (`--lr rule`: every size at the rule's LR instead of its best). |
| `check-anneal` | Scaling study, step 3: constant LR with EMA against a run that anneals its LR to zero over the same steps. |
| `fit-shape` | Scaling study, shape: at equal compute, the loss against depth x width (a fitted surface, the best aspect ratio at each size), MLP size, head size and context length, with seed noise. |
| `fit-optim` | Scaling study, optimizer settings: at equal compute, weight decay, AdamW beta2, warmup, tokens per step (with its learning rate), gradient clipping and a document mask of one size against the shape grid's run of that size. |
| `prepare-evals` | Downloads the evaluation sets that are not in the HF cache (WikiText, PG-19, MMLU, ...) and saves the validation documents' URL and edu score (`validation/docs.json`) for the per-slice losses. |
| `eval` | Scores checkpoints (run directories: their `last.ckpt`, EMA weights) on the evaluation suite below, offline; writes keyed reports in `eval/` and `eval/<task>/<metric>` to the run's W&B summary (full evaluations only). |
| `synth` | Builds the synthetic evaluation sets from the validation split (`--n 500` items, `--seed`, `--block-size 2048`, `--show 5` items printed to read, `--out` for another directory): JSONL files and a `manifest.json` with their SHA-256s. No model or hand labels are involved. |
| `baseline` | Scores a GPT-2-style Hugging Face model (`--model openai-community/gpt2`, from the HF cache) on the text tasks, with the same items and scoring as `eval`, for comparison: `--tasks`, `--limit`, `--limit-tokens`, `--synth` (the synthetic sets' directory), `--out` (`baseline.json`, saved after each task). Skips `val`, `synth_copy` and `synth_loop`, whose data are in our tokenizer or corpus. Accuracies and `bpb` compare across tokenizers; a per-token loss does not. |

Logged metrics: `train/loss`, `train/tokens_seen` and `train/flops` (cumulative over all devices; `flops` counts
matmul FLOPs at the full context, see `Config.train_flops_per_token`), `val/loss`, `val/bpb` (bits per UTF-8 byte,
comparable across tokenizers), `val/tokens_seen` and `val/flops` (the totals again, logged with the validation metrics so they can be the x-axis of a `val/` plot), and a text sample at every validation (`samples`), plus the shared `lr-`, `perf/` and
`stats/` groups. There is no test split in these corpora: validation picks the checkpoint and is the final score. The validation set is
`--val-tokens` tokens (2M) of evenly spaced windows, the same in every run whatever the micro-batch, so runs are comparable. The
run's config in W&B also has `n_params`, `n_params_body` (outside the embedding), `flops_per_token` and `peak_lr`.

Files:
- `cli.py`: the one entry point; each command is a short function.
- `config.py`: `Config` (the model, optimization and evaluation fields on top of `zoo.training.RunConfig`), `PrepareConfig`, `SampleConfig`, `PrepareEvalsConfig`, `EvalConfig`, and the analysis commands' `LRFitConfig`, `ScalingConfig`, `ShapeConfig`, `OptimConfig`, `AnnealConfig`.
- `scaling.py`: the analysis behind `fit-lr`, `fit-scaling`, `check-anneal`, `fit-shape` and `fit-optim` (numpy and matplotlib only; reads the finished runs' `config.json` and `csv/metrics.csv`).
- `model.py`: the network and its KV-cache `generate`, shared by every stage.
- `pretrain.py`: `LitGPT`, the pretraining `LightningModule`.
- `data.py`: the corpus location, special tokens and `GPTData` (shuffled windows over the shards).
- `prepare.py`: `SOURCES` (a new dataset is one more entry) and the sharded tokenize-and-write pipeline.
- `evals.py`: the evaluation suite behind `prepare-evals` and `eval` (the `Scorer` over a checkpoint, one function per task).
- `sweeps/`: the scripts that made the runs in the W&B `gpt` project, run as plain shell (not W&B sweeps): `embeddings.sh` (tied baseline, untied,
  tied + input projection; group `embeddings`) and `ctx_compute.sh` (block size 512 to 4096 against FLOPs budget 3e15 to 3e17, each budget resuming the
  last; group `ctx-sweep`) and `muon_vs_adamw.sh` (`grid`: AdamW and Muon learning-rate grids at 6e15 FLOPs; `extend`: the best two of each to 1.2e16 and
  2.4e16; group `muon-vs-adamw`). `--optimizer muon` trains the 2D matrices inside the blocks (except a mixture of experts' routers) with Muon at `--muon-lr` (AdamW units, torch's `match_rms_adamw`;
  0 = `--lr`, momentum `--muon-momentum`), and the embedding, input projection and norms with AdamW at `--lr`. `muon_lr_width.sh` (group `muon-lr-width`) repeats the Muon LR grid at a larger model (8 x 384) at 3.8e16 FLOPs, extends the best to 7.6e16 and 1.53e17, and checks the batch size (16k, 64k, 128k tokens) at 6 x 256. `shape_ladder.sh` (group `shape-ladder`) runs depth x width (3, 6, 12 layers against 256, 384, 512 wide) with an LR grid per shape, two global layers and a 64k batch;
  `ffn_ratio.sh` (group `ffn-ratio`) the SwiGLU hidden size (`--ff-mult` 2, 4, 6) at 8 x 384 and 6 x 512; `large_shapes.sh` (group `large-shapes`) the 60M to 124M shapes (12 x 640, 18 x 512,
  8 x 768, 24 x 448, 12 x 768, 30 x 576, 17 x 768, 14 x 832) at 10 tokens per parameter on the 3B-token build, an LR bracket at 12 x 640, and the follow-ups (`followup`). Its `final` stage continues
  14 x 832 to 40 tokens per parameter on the 13.3B-token build and scores it, and `decay` branches a copy off that run's last checkpoint with the LR falling to zero over 10% more steps (group `final`; `FINAL_*` pick another shape). `wiki` repeats `decay` on a `cli.py mix` corpus (the whole base followed by Wikipedia, sized so that Wikipedia is 20% of the windows the final run had not seen), so the resumed run trains on new FineWeb-Edu and new Wikipedia only; `MICRO=4096` shrinks the micro-batch to fit beside other users of the GPU.
  `DRY=1` prints the commands. The TinyStories sweeps of the scaling study below (`scaling_*.yaml`, `scaling_*.sh`) are no
  longer in the tree, as their runs are not in W&B: they are in git history, e.g. `git show f1e8724:projects/gpt/sweeps/scaling_lr.yaml`, and the
  sections below name them as they were.

Notes:
- **Shards.** Text goes to temporary shards of `--shard-mb` MB and tokens to `--shard-tokens` tokens per `.npy`
  shard, so RAM stays bounded whatever the corpus size. `zoo.data.text.Shards` reads them as one array.
- **Rebuilds.** `prepare` stages a new version in `.builds/` and switches `current` after the tokenizer and both splits are ready.
  Checkpoints record the version they trained on. Keep old builds while any checkpoint or active reader still uses them.
  Legacy flat directories remain readable.
- **Tokenizer.** gigatoken trains the BPE and encodes (in Rust, in parallel). Ids 256, 257, 258 are `<|endoftext|>`, `<|im_start|>`
  and `<|im_end|>`; the chat markers are unused in pretraining and reserved so SFT can use them without a new vocabulary.
- **Loss.** Apple's cut cross-entropy (`--loss auto`: CUDA with bf16) computes the loss from hidden states and the tied
  embedding, so the logits are never materialized. Elsewhere `auto` falls back to its `torch.compile` version.
- **Attention.** Plain causal attention is `F.scaled_dot_product_attention`, which uses FlashAttention on CUDA in bf16.
  `--doc-mask` keeps each token inside its own document with FlexAttention.
  `--global-layers 1,2,3,4` (1-indexed) keeps full attention on those layers and gives every other layer a sliding window of
  `--window` tokens (default 512; with FlexAttention, also combined with `--doc-mask`). With the flag unset all layers are global, and a window
  of `--block-size` or more is full attention, so it only does something at a context longer than the window (e.g. `--block-size 2048`).
  The FLOPs per token count a windowed layer's attention over `window` positions. Generation still keeps every key in the KV cache
  (at most `block_size`) and masks the window.
- **DeepSeekMoE.** `--moe-experts N` turns the MLP of every layer after the first `--moe-first-dense` (1) into a mixture of experts as in the DeepSeekMoE paper (Dai et al. 2024):
  `--moe-shared` (2) shared experts that every token passes through, plus `N` small routed experts of which each token uses the `--moe-top-k` (6) with the highest softmax score of a linear
  router, their output weighted by that score (not renormalised). An expert is a SwiGLU of hidden size `--moe-expert-mult` (0.25) x the dense MLP's, rounded up to `--multiple-of`
  (the paper's 1/m), so the defaults with `--moe-experts 64` are DeepSeekMoE 16B's layer: 2 + 6 active experts of a quarter size each, 2 dense MLPs' worth of parameters per token out of 16.5 in total.
  The first layer stays dense because the paper found its load balance converges slowest. `--moe-aux` (0.001, the paper's alpha_1 for 16B; 0.01 for its 2B) weights the paper's expert-level balance loss
  (per sequence, summed over the MoE layers); it is added to the training loss only, so `train/loss` and `val/loss` stay plain
  cross-entropy and compare with dense runs. 0 turns it off and lets the router collapse. Without `--moe-experts` the model, its parameters and its checkpoints are the dense ones.
  - *Accounting.* `n_params` counts every expert, `n_params_active` (logged to W&B, printed by `describe` and `pretrain`) only what a token uses, and FLOPs per token (so `--max-flops`) count the router,
    the shared experts and the `--moe-top-k` routed ones, not all `N`. To compare with a dense model at equal active FLOPs, give the dense one `--ff-mult` of about `(moe-shared + moe-top-k) x moe-expert-mult x 8/3`.
  - *Logged.* `train/moe_balance` (the balance term averaged over the MoE layers: 1 = every expert gets its share, up to `moe-experts / moe-top-k` when a few take everything) and `train/moe_imbalance`
    ((busiest expert's load - mean) / mean, per micro-batch, averaged over the layers; 0 = even). Watch the second: a router that collapses shows it long before the loss does.
  - *Dispatch.* `--moe-impl auto` runs the routed experts as one grouped GEMM (`torch.nn.functional.grouped_mm`) on CUDA with bf16: tokens are sorted by expert and each expert's group is padded to a
    multiple of 16 rows in a buffer of static size, so there is no host sync, no token is dropped and the layer compiles. Elsewhere (CPU, MPS, fp32) it loops over the experts, which is slow (a host sync per layer; it runs eagerly even in a compiled model) but gives the same
    numbers (the tests check their values and gradients against each other, and the values against a per-token reference). `--moe-impl grouped` forces the first (fp32 on CPU works too), `loop` the second.
  - *Optimizer.* The routed experts are stacked 3D tensors and torch's Muon takes 2D matrices only, so with `--optimizer muon` they, and the routers, train with AdamW at `--lr` (weight-decayed, like the embedding);
    the attention, dense MLPs and shared experts use Muon. `--lr` then matters for most of a MoE model's parameters, unlike in the dense Muon runs.
  - *Not included.* DeepSeek-V2's device-limited routing and device-level balance loss (one GPU), and DeepSeek-V3's sigmoid gate with bias-based load balancing (no balance loss).
- **Batches.** A step is `--global-batch` tokens (16,384); `--batch-size` is the per-device micro-batch in sequences and gradient accumulation makes up the rest (it must divide evenly). `--micro-tokens N`
  sets `--batch-size` from a token count instead (`N // block_size`, at most the step), so a sweep over `--block-size` or `--global-batch` keeps one micro-batch size in tokens and, with `N` the step, no accumulation. CUDA graphs
  cannot accumulate gradients (the next replay overwrites the previous micro-batch's gradient tensors), so a run that accumulates compiles without them (`compile_(..., cudagraphs=False)`, automatic here): the same
  numbers, a little slower. Windows are consecutive, shuffled each epoch; a run is usually under one epoch, so `--max-steps` ends it (`--epochs` is -1).
- **Multi-GPU.** `--devices N` trains with DDP. It is wired up but not yet tried.

## Evaluation

`prepare-evals` fetches what the HF cache lacks (WikiText, PG-19, MMLU, and the sets added later: COPA, Winogrande, StoryCloze, CBT and LAMA, which is 116 MB) and, for FineWeb-Edu, saves the
validation documents' URL and edu score to the active build's `validation/docs.json`. For cache-only scoring, set
`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`. Use `--no-wandb` to skip publishing results.

- `--quick` is a fast check: 500 items per task, 2M tokens of each loss set, and val, wikitext, blimp, hellaswag, piqa and sciq (each only where the flag is not given). It is saved apart from a full
  evaluation and never logged to W&B; its error bars are about twice as wide.
- `--compile` compiles the network for the scoring and pads every pass to one of a few widths (128, 256, 512, 1024, `block_size`) so that it compiles a handful of times; results match the eager ones to float rounding
  (a test checks the padding). Eager attention runs FlexAttention unfused, so this is meant to be faster; it has not been timed yet, so it is off by default.
- `--hf <model id>...` scores Hugging Face causal LMs (e.g. `HuggingFaceTB/SmolLM2-135M openai-community/gpt2`) on the same texts. The token-id sets (`synth_copy`, `synth_loop`) are left out by default and refused by name; the synthetic sets are scored when built. The loss sets are in bits per byte, which does not depend on the tokenizer, and our
  validation shards are decoded back to text (lossless: the bytes match the corpus metadata) and re-tokenized. Results go to `<runs>/gpt/hf/<model>/eval/` and, as a full evaluation, to W&B as one run per model in the
  group `hf-reference` (eval values only).

Each completed task is saved to `<run dir>/eval/<key>.json`, keyed by the checkpoint SHA-256 and evaluation settings.
Calls with matching keys can fill in tasks over time. Full evaluations also update `<run dir>/eval.json` with the latest
full report. Quick checks using `--limit` or `--limit-tokens` have their own reports. W&B metrics use
`eval/<task>/<metric>`, one history row at the run's last step so charts have a point (a full evaluation only: a `--limit` check does not overwrite it) and the run ID from the run's W&B directory when available. By default `eval` runs every task
for FineWeb-Edu and `val` plus BLiMP for TinyStories.

| Task | Measures | Reports |
| --- | --- | --- |
| `val` | the corpus's own validation split, all of it (not the 2M-token subset of training), by position in the window and by document length; FineWeb-Edu also by URL domain and edu score | `loss`, `bpb`, token `acc`; `loss_2m` is the training `val/loss` windows |
| `wikitext` | WikiText-2/103 test (the same text), detokenized as GPT-2 does | the same, and `word_ppl` |
| `pg19` | the middle `--pg19-chars` (40,000) characters of each of the 100 PG-19 test books: book-length text | the same |
| `blimp` | grammar: is the good sentence more likely than the bad one? 67 paradigms of 1,000 pairs | `acc`, overall, per `linguistics_term` (13) and per paradigm (local report only) |
| `arc_easy`, `arc_challenge`, `hellaswag`, `piqa`, `sciq`, `mmlu` | zero-shot multiple choice (MMLU as cloze: the answer's text, not its letter) | `acc`, `acc_norm`, `bpb` of the correct answer, `chance` |
| `lambada` | the last word of a passage | `acc` (greedy decoding gets the whole word), `ppl` of the word |
| `copa`, `winogrande`, `story_cloze` | commonsense and discourse, as multiple choice: COPA's cause or effect (harness format: `<premise> because/therefore <choice>`; the 400 training items join the 100 validation ones, 500 in all, for a 2% standard error), Winogrande's referent (partial scoring: the rest of the sentence behind each option), the ending of a StoryCloze 2016 story (1,871) | the same as the other multiple-choice sets |
| `cbt_cn`, `cbt_ne` | Children's Book Test: which of 10 candidates fills the blank in the 21st sentence after a 20-sentence story (common nouns; named entities). The whole sentence is scored per candidate (Radford et al.). 1,000 items evenly spaced over the test split (`CBT_ITEMS`), each a 10x story-length batch | the same; `chance` 0.1 |
| `lama` | facts (LAMA T-REx): the relation's template with the subject and each of 10 candidate objects, scored as a sentence from the end-of-text token. 100 facts per relation (`LAMA_PER_RELATION`), from a Hub mirror of the 1.3M evidence sentences, de-duplicated | the same, `acc_macro` over relations (per relation in `subjects`, local report only) |
| `synth_kv` | a value stated about one of three people (colour, town, pet or food), recalled after 0 to 1,536 tokens of prose (the nominal distance; each item's measured filler is in `distance_tokens`, up to 96 tokens short of it) | `acc` by distance (`buckets`: `d0`, `d256`, `d512`, `d1024`, `d1536`), `chance` 1/3 |
| `synth_copy` | a random token sequence (ids, never words), then its first k tokens again: the token that follows, for sequences of 32 to 512 tokens | `acc` by length (`L32` to `L512`), `chance` 1/4 |
| `synth_fact` | twenty common facts (capitals, chemical symbols, young animals), four candidates of equal token count: a sanity floor, since LAMA is the factual test | `acc`, `chance` 1/4 |
| `synth_repetition` | a sentence after an unrelated control sentence (0 copies) and after 1 to 5 copies of itself | `gain_bits`, the bits per token that the copies save against the control (with `gain_bits_se`, and `gain_by_copies`); `base_bits` and `copy_bits` per token |
| `synth_loop` | 32 validation prompts of 64 tokens, then 128 greedy tokens: how much the model repeats itself | `rep4` (share of 4-grams already seen), `distinct2`, `looped` (share whose last 32 tokens occurred earlier in the continuation) |
| `synth_lambada` | the last word of a prose passage of up to 1,500 tokens whose earlier occurrence is in the passage: a word that a trigram model of the training data does not predict from its two previous tokens | `acc` and `ppl` of the word, by distance to the earlier occurrence in words (`lt30`, `30to99`, `100to299`, `300plus`; approximate) |

- **Conventions.** Every prompt starts behind an end-of-text token, as a document does in training; the prompts and answers are the lm-evaluation-harness ones
  (`Question: ...\nAnswer:`, HellaSwag's cleaned context). Long continuations use a rolling window with up to `block_size`
  preceding tokens per target. `acc` takes the answer with the highest total log-probability, `acc_norm` the highest per byte of answer.
  The `bpb` of the correct answer is smooth while the accuracy is still at chance, which is what a scaling-law fit needs. Loss sets are scored as in training, in windows of `block_size`
  tokens (a model never sees more context than it was trained with), and their `bpb` is the training `val/bpb` formula.
- **Noise.** Every accuracy has its binomial standard error (`acc_se`): about 1.4% on a 1,000-item set, 0.5% on HellaSwag, 0.2% on BLiMP. A difference under two standard errors is not a result.
- **Synthetic sets.** `cli.py synth` writes them to `<DATA_ROOT>/gpt/<dataset>/synthetic/` (`--out` changes it): 500 items each of kv, copy and repetition, 125 per lambada distance, 20 facts and 32 loop prompts. The sets are shuffled, so `--limit` takes a random sample, and `manifest.json` gives each file's SHA-256 and the counts requested, built and available. An eval reads a set only when its digest still matches the manifest, and records it in the result. Items are built to fit `--block-size` (2048 by default): a model with a shorter window skips the longer ones and reports how many. A kv item's bucket is its nominal distance; its measured filler, which lies 0 to 96 tokens under that, is kept as `distance_tokens`. The lambada trigram model counts the first 20M training tokens (`LM_TOKENS`), and a candidate is kept only when that model gives its target a geometric-mean probability of at most 0.02 (`LOCAL_MAX_P`). The sets are for seeing what a model does with long-range context, not a leaderboard: at 100 items the standard error is about 5 points.
- **Long answers.** An item whose longest answer fills the window cannot be scored by that model, so it is left out and counted in `skipped` (PIQA has recipes of 300 tokens: one of
  the first 500 items against a 256-token window, none at 1,024). A prompt longer than the window loses its start.
- **Checked.** On a finished TinyStories run `loss_2m` equals the logged `val/loss` to 1e-4, and the two scoring paths (windows; padded prompt + answer batches) agree to 2e-6. On a random
  FineWeb-Edu model (4.6M parameters) every loss and slice is `ln(32768)` and every accuracy is at chance, the whole suite runs in under two minutes on a shared GPU, and
  `docs.json` lines up with the shard stream document by document (tokens and bytes per document correlate 0.994; shifted by one document, 0.0). Each task's result is written to `eval.json` as it finishes.

### Resuming a run

`--cooldown N` makes the last N steps of a run decay the LR linearly from the peak to `--min-lr-ratio` x peak (constant before: `--lr-schedule` stays `constant`). With `--resume` it branches a decayed copy
off a constant-LR run: set `--max-flops` so that max steps minus N is the checkpoint's step (`sweeps/large_shapes.sh decay` does the arithmetic). The run it came from is untouched, and the copy cannot be extended.

`pretrain --resume <ckpt> --max-flops <TOTAL>` continues a run: weights, EMA, optimizer, step and token count come from the checkpoint, and the data continues on windows it has not seen. The training order is a fixed permutation of the corpus seeded by `--seed` (`data.PermSampler`), and every checkpoint records how many windows were consumed (`data_order`). `--max-flops`/`--tokens-per-param`/`--max-steps` are the run's total, so raise them; the model and optimizer flags must equal the checkpoint's (a mismatch is an error naming the flags), and the LR must be `constant` (a decaying schedule depends on the total length). Because a constant LR with EMA does not depend on the planned length, the first k steps of a long run equal a k-step run, so a resumed run is a longer run. The budget is capped at one pass over the corpus (the printed `WARNING` says so when `--max-flops` or `--tokens-per-param` asks for more): going further would repeat data. A checkpoint made before this flag has no `data_order`: `--resume` refuses it unless `--allow-repeat-data` (a fresh permutation then repeats about `windows seen / corpus` of the data). The resumed run is a new run id and W&B run; its step counter continues from the checkpoint. The corpus may be another build, or another dataset name, if it starts with the checkpoint's (the tokenizer, the validation split and every training token are checked): `cli.py mix --base-tokens <all of the base>` writes such a corpus, the base followed by Wikipedia.

## Scaling laws

A study of how the validation loss depends on model size `N` and training tokens `D`, first on TinyStories (cheap, and the place
to debug the method), then on FineWeb-Edu (where the law is meant to live: TinyStories is one pass over 486M tokens, so its IsoFLOP
profiles are data-limited and the parametric fit is the main tool there).

For the token holdout, learning-rate selection uses the validation rows through the cutoff.

The method rests on a constant LR and an EMA whose window is a share of the steps so far (see above): the first k steps of a run do
not depend on how long it was planned to be, so every validation row (`val/loss` against `val/flops`) is the result of a shorter run
too, and one run per size gives a whole loss-versus-compute curve. The sweeps are therefore over model size, not size times budget.
Sizes come from one knob, `--n-layers` with `--aspect 64` (width = 64 x layers, head dim 64), and every ladder run goes to
`--max-flops 1e17` or one epoch, whichever is first. All the sweeps use `--ema 0.99999` (it only caps the window), `--val-every 500`
(200 in the shape sweeps) and `--sample-tokens 0`.

| Step | Sweep (`scaling_*` files in git history at f1e8724, `projects/gpt/sweeps/`) | Group | Analysis |
| --- | --- | --- | --- |
| 1. Learning rate | `scaling_lr.yaml`: 3, 6 and 8 layers x 5 LRs, 5000 steps | `tinystories-lr` | `cli.py fit-lr`: the best LR per width, and the rule `LR*(width) = LR0 (width / 256) ^ -p` to pass to later sweeps as `--lr LR0 --lr-width-exp p` |
| 2. Ladder | `scaling_ladder.yaml`: 2 to 12 layers (0.9M to 88M parameters) at the rule's LR; `scaling_bracket.yaml`: the LR x0.7 and x1.4 for 2 and 4 layers, and `scaling_bracket_ext.sh` (a script: a W&B grid would cross the sizes with every LR): x0.5 for 2 and 4 layers and x0.7 for 3, since the best was at the bracket's lower edge, and `scaling_bracket_mid.sh`: 6 layers at x0.5 and x0.7 for 10,000 steps and at x0.5 for the full run; `scaling_seeds.yaml`: seeds 1 and 2 of 3 and 4 layers | `tinystories-ladder` | `cli.py fit-scaling`: seed noise, IsoFLOP profiles, `L(N, D) = E + A N^-alpha + B D^-beta` with bootstrap error bars, the compute-optimal split, and held-out checks (the two largest sizes; the rows beyond 2e8 tokens) |
| 3. Anneal | `scaling_anneal.yaml`: 3, 6 and 8 layers x 2500, 10000 and 29500 steps, cosine to zero, no EMA; `scaling_anneal_mid.yaml`: 3 and 6 layers x 5000 and 20000 steps | `tinystories-anneal` | `cli.py check-anneal`: the final loss against the ladder run's loss at the same step |
| Shape | `scaling_shape.yaml`: 2 to 12 layers x width 128 to 384, each to 3e15 FLOPs; `scaling_shape_seeds.yaml`: two more seeds of two cells; `scaling_ff.yaml`: MLP size; `scaling_heads.yaml`: head size; `scaling_block.yaml`: context length; `scaling_ff_aspect.yaml`: MLP size at other aspect ratios; `scaling_shape_lr.yaml` (group `tinystories-shape-lr`): 2, 4, 8 and 12 layers at width 192 x two LRs around the rule's | `tinystories-shape` | `cli.py fit-shape`: all of them at equal compute (1e15, 2e15, 2.5e15 FLOPs, read off each run's validation curve), and the LR by depth: whether the width-only LR rule is fair to every depth of the grid |
| Optimizer | `scaling_wd.yaml`, `scaling_beta2.yaml`, `scaling_warmup.yaml`: weight decay 0 and 0.3, AdamW beta2 0.9 and 0.99, warmup 50 and 1000 steps; `scaling_batch.yaml`: 8192 and 32768 tokens per step x three LRs, and `scaling_batch_edge.sh`: three more LRs beyond its bracket's ends; `scaling_beta2_ext.sh`: beta2 0.99 with two more seeds and beta2 0.999; `scaling_wd_ext.sh`: weight decay 0 with two more seeds; `scaling_misc.sh` (a script, not a sweep: a W&B grid would cross the settings): gradient clipping off and 0.3, a document mask; all on the 4-layer size (4.3M parameters), to 3e15 FLOPs | `tinystories-optim` | `cli.py fit-optim`: each against the shape grid's run of that size at equal compute, the best LR at each batch size |
| Shape, larger | `scaling_shape_large.yaml`: 3, 6, 12 layers x width 256 to 512, each to 8e15 FLOPs | `tinystories-shape-large` | `cli.py fit-shape --group tinystories-shape-large --flops 4e15 6e15 7.5e15` |

Each sweep is created once (`uv run wandb sweep --project gpt projects/gpt/sweeps/<file>`) and run with `uv run wandb agent
<entity>/gpt/<sweep id>`; the commands are also in each file. The analysis commands read the finished runs of a group from
`<RUNS_ROOT>/gpt/<run id>/` (no network), print the fits and write their figures and `results.json` to
`<RUNS_ROOT>/gpt/scaling/<group>/`. They read many finished runs and belong to none, so they have no W&B run: their PNG figures and
`results.json` stay on disk (the one exception to logging images to W&B). Choices worth knowing:
- `N` is every parameter with the tied embedding counted once (`--params total`); `--params body` leaves the embedding out, and the
  fit prints both. A ladder run is its size's best learning rate (the rule's, or a bracket's) with seed 0; `--lr rule` takes only the runs at the
  rule's LR (`--rule-lr`, the ladder's base LR), so every size has the same recipe (2 to 4 layers have brackets, the larger sizes do not).
- `fit-scaling` uses validation rows from `--min-tokens` (1e8) on: earlier ones are the warmup and the early transient, where the loss
  is not yet a power law, and including them moves the exponents. It refits at several cuts (`--cuts`) and prints the exponents, the
  compute-optimal size and the loss at 1e17 FLOPs for each, so the dependence is on the page (the cut moves `beta` a lot; the
  compute-optimal size and the loss it predicts much less). `beta` is also the exponent the data pin down least: the printout
  refits with it fixed to show how the compute-optimal split moves.
- The shape sweeps compare at equal compute, not equal parameters: a wider network sees fewer tokens, and that is the trade that matters.
  `fit-shape` reads each run's validation curve at 1e15, 2e15 and 2.5e15 FLOPs (every cell of the grid gets to 2.5e15) and leaves a run out
  of a budget it reaches with fewer than `--min-tokens` (1e7, 3x the warmup) tokens; 3e7 would drop every cell above about 12M parameters,
  the ones that show where the loss turns up for a model that is too big for the budget. The transient costs a big cell a little, so
  rerun with `--min-tokens 3e7` to see what the cut moves (the best aspect ratio at a given size moves little; the size axis more).
  The MLP variants also print a size-corrected gap (the raw gap minus what the fitted depth x width surface gives for moving to the
  variant's size); it extrapolates the surface at the biggest size, where it is not to be trusted. The better estimate is the joint fit
  that follows: one surface for every cell and seed plus one offset per MLP / head variant (with standard errors and the residuals by
  cell), so the variants help pin the surface down. Its offsets are at equal parameters, aspect ratio and compute: a bigger MLP also
  sees a few percent more tokens (less of its FLOPs go to attention and the output layer), which is part of what it measures. With
  `scaling_ff_aspect.yaml` it also prints how an MLP offset changes with the aspect ratio.
- The mean validation loss over a window is not comparable across context lengths (a longer window has more late, easy positions), so
  `--val-by-pos` also logs it by position range (`val/loss_pos_<from>_<to>`) and `fit-shape` compares the ranges every length has.
- `fit-optim` compares one size (the 4-layer, 4.3M parameters) at a few optimizer settings with the shape grid's run of the same size,
  at the same budgets. The base cell's seed noise (printed) is the scale for comparing two different runs; a setting is compared with the base cell
  of the same seed (same initialization and data order), and a replicate (the same setting with another seed) with the base cell of its own seed,
  printed as `(seed n)`. Such paired differences repeat much more tightly than the seed noise (weight decay 0 gave -0.0099, -0.0102 and -0.0101 at 2.5e15),
  so a replicated gap of a few thousandths is real, but it is for this one size and length.
- A run of an interrupted sweep that did not finish is skipped (and listed), so a lost grid cell is visible as a missing size; rerun it
  by hand with the same flags.
- A sweep with a boolean (`--val-by-pos`) needs `${args_no_boolean_flags}` in its `command`: tyro takes a bare `--flag`, not `--flag=True`.

### Every variable of a run

| | Variable (flag) | Ladder / default | In the study |
| --- | --- | --- | --- |
| Axes | model size `N` (`--n-layers` with `--aspect`) | 2 to 12 layers, width 64 x layers, 0.9M to 88M parameters | swept |
| | training tokens `D` (`--max-flops`, or `--max-steps` x `--global-batch`) | one run's validation curve covers every budget up to its own | swept |
| Tuned | peak LR (`--lr` at width 256, `--lr-width-exp`) | 2e-3, falling as 1 / width | calibrated at 5000 steps (`fit-lr`); bracketed at full length for 2 to 4 layers (the rule is 0.02 too high there, the best x0.5 or lower) and for 6 layers (x0.5 is 0.015 better than the rule at 29,500 steps, equal at 10,000); depth at fixed width: `scaling_shape_lr.yaml` (no effect at width 192 up to 2.5e15 FLOPs) |
| Shape | depth against width at a given `N` (aspect = width / layers) | 64 | `scaling_shape*.yaml`: the best aspect is about 26 (N / 1M)^0.30; aspect 64 costs +0.017 at 1M, +0.005 at 4M and under 0.002 from 8M |
| | MLP size (`--ff-mult`: hidden / width; 0 = Llama's 8/3, rounded up to 32) | 8/3 | `scaling_ff.yaml`: 1, 2, 4, 6 at aspect 64; `scaling_ff_aspect.yaml`: 1 and 4 at aspect 24 to 128: x1 is +0.015 worse, the others are within 0.006, and there is no interaction with the aspect ratio |
| | head size (`--head-dim`; heads = width / head size) | 64 | `scaling_heads.yaml`: 32, 128: within 0.006 |
| | context length (`--block-size`; `--micro-tokens` keeps the micro-batch size in tokens) | 256 | `scaling_block.yaml`: 128 to 1024: a longer window is no better here (TinyStories documents are short: median 194 tokens, 11% of tokens sit beyond position 256 of their document) |
| | vocabulary (`prepare --vocab-size`; the embedding is tied) | 4096 | not tested (it changes the corpus, so the tokens) |
| Optimizer | tokens per step (`--global-batch`) | 16,384 | one size (4-layer): `scaling_batch.yaml` and `scaling_batch_edge.sh`, 8192 and 32768 with four or five LRs each: the best LR goes as batch^0.7 (1.2e-3, 2e-3, 3.2e-3), 16,384 is fine; the LR rule is for 16,384, and the critical batch size grows with the model |
| | weight decay, AdamW beta2, warmup | 0.1, 0.95, 200 steps | one size (4-layer): `scaling_wd.yaml` (0: -0.010 over three seeds, 0.3: +0.031 at 2.5e15 FLOPs), `scaling_beta2.yaml` (0.9: +0.008, 0.99: -0.005), `scaling_warmup.yaml` (50: 0, 1000: +0.002, early +0.023), replicates in `scaling_beta2_ext.sh` and `scaling_wd_ext.sh` |
| | AdamW beta1 | 0.9 | not tested (not a flag) |
| | gradient clipping (`--grad-clip`) | 1.0 | one size (4-layer): `scaling_misc.sh`, off and 0.3: no difference: -0.0012 / -0.0016 at 2.5e15 for off / 0.3 |
| | schedule and weight average (`--lr-schedule`, `--ema`) | constant, EMA with a window of a ninth of the steps | against cosine to zero in `scaling_anneal*.yaml`: annealing is worse below about 5,000 steps and better beyond (-0.05 at 29,500 steps for a small model) |
| | initialization, RoPE theta (`--rope-theta`), norm epsilon, precision | std 0.02 (0.02 / sqrt(2 x layers) on the residual outputs), 1e4, 1e-5, bf16 | not tested |
| Data | corpus, one pass at most | TinyStories, 486M training tokens (a full ladder run, 29,500 steps, uses 483M) | FineWeb-Edu next |
| | document mask (`--doc-mask`: attention stays inside a document; off = documents concatenated) | off | one size (4-layer): `scaling_misc.sh`: no difference: +0.003 at 2.5e15 |
| Evaluation | validation tokens (`--val-tokens`), validation interval (`--val-every`) | 2M, 500 steps (524,288 and 200 in the shape sweeps) | fixed windows, the same in every run |
| | seed (`--seed`: initialization and data order) | 0 | noise from extra seeds in `scaling_seeds.yaml` and `scaling_shape_seeds.yaml`: std about 0.005 (0.0065 for the 3-layer ladder size at 29,500 steps) |

### Stage 1 results (TinyStories)

Everything below is TinyStories (4096-token BPE vocabulary, 486M training tokens of which a full run's 29,500 steps use 483M, context 256), one seed unless a count is given, read off
validation curves at equal compute. Single-run noise is a standard deviation of about 0.005 in validation loss (three seeds of the 4-layer and
6-layer cells of the shape grid; 0.0065 at the end of a full ladder run and 0.008 to 0.010 earlier for three seeds of the 3-layer size), so a difference under about 0.01 is not a finding
unless the two runs share a seed. For scale: a model twice as big or small as the compute-optimal one costs
0.02 to 0.05, a learning rate 2x above the best costs 0.01 to 0.02, the best depth/width split is worth 0.003 to 0.006 at the compute-optimal size.

#### Learning rate

- The best peak LR falls as 1 / width: `LR*(width) = 2.06e-3 (width / 256) ^ -0.99` (widths 192, 384, 512 at 5000 steps: 2.5e-3, 1.3e-3, 1.0e-3;
  jackknife on the exponent +-0.07; the loss is quadratic in log LR, 0.014 x (octaves from the best) squared: an LR 2x off the best costs 0.014). The sweeps use `--lr 2e-3 --lr-width-exp 1.0`.
  The wide models are the fragile ones: at 5000 steps the loss blows up at 6.5e-3 for width 384 and at 3.6e-3 for width 512, 4.7x and 3.5x the rule's LR (2.6x and 1.9x still trained).
- Depth barely moves it; run length does (2 to 6 layers). At width 192 the rule's LR is within 0.003 of the best of three LRs at 4, 8 and 12
  layers at budgets up to 2.5e15 FLOPs (6,000 steps or fewer); 2 layers prefer a lower LR (by up to 0.008, at the edge of the three). In the ladder's full
  runs (29,500 steps, 483M tokens) the best constant LR is lower: four LRs (x0.5, x0.7, x1, x1.4 of the rule) at 2 and 4 layers put the best at x0.5, the
  lowest, in both (2.0e-3 and 1.0e-3 at their widths; a parabola through the four points puts the minimum at about x0.4, only 0.001 lower), and the rule's own LR
  is 0.021 and 0.020 worse than that cell (2.0494 against 2.0283 at 2 layers, 1.6346 against 1.6148 at 4); at 3 layers x0.7 is 0.020 better than the rule (1.7776
  against 1.7977; no lower cell was run). At 10,000 steps the rule costs 0.010, 0.013 and 0.007 at 2, 3 and 4 layers, but nothing at 6 layers (12M parameters:
  x0.5, x0.7 and x1 give 1.5540, 1.5549 and 1.5552). At 29,500 steps 6 layers also prefer less: x0.5 gives 1.4546 against the rule's 1.4692, so the rule costs
  0.0146 there (two LRs were run at that length). A constant LR with an EMA wants a lower peak the longer it runs, so the rule, calibrated at
  5,000 steps, is about right for runs of that length and costs 0.015 to 0.021 at 29,500 steps for 2 to 6 layers; x0.5 was the lowest LR tried at every
  full-length bracket, so the best may be lower still (`bracket.png`). Why is not established: tokens per parameter does not explain it (2, 3 and 4 layers cost the same
  0.020 at 29,500 steps though their tokens per parameter differ by 2x, and 6 layers at 10,000 steps cost nothing). The ladder's other sizes (5, 8, 10 and 12 layers)
  were run only at the rule, so the law below is shown both with every size at the rule and with 2 to 4 and 6 layers at their best LR. Whether an annealed
  run wants the same LR was not measured (the annealing runs use the rule's).

#### Depth against width (`scaling_shape*.yaml`)

- At a given parameter count the best aspect ratio (width / layers) grows with size, about `aspect* = 26 (N / 1M) ^ 0.30`:
  26 at 1M parameters, 32 at 2M, 39 at 4M, 44 at 6M, 48 at 8M, 54 at 12M, 59 at 16M (68% intervals within +-3 to 6 at 2.5e15 FLOPs; nearly the same
  at 1e15 and 2e15, so it hardly depends on tokens per parameter). The loss rises about 0.010 per doubling of the aspect ratio away from it.
- The ladder's aspect 64 therefore costs +0.017 at 1M, +0.010 at 2M, +0.005 at 4M, +0.003 at 6M, +0.002 at 8M and nothing from 12M. At the
  compute-optimal size (3.2M at 1e15, 4.7M at 2e15, 5.3M at 2.5e15 FLOPs) the best aspect is 39 to 43 and the gain over aspect 64 is 0.003 to
  0.006: below the noise of one run. Refitting the ladder with that cost removed leaves the law where it was (alpha 0.443 to 0.431, the
  compute-optimal exponent unchanged), so the ladder's fixed aspect does not bias the compute-optimal split.
- The cells too big for the budget show where the loss turns up: at 2.5e15 FLOPs a 12-layer, 384-wide model is 0.18 worse than the best cell.
- Nine larger cells (3, 6 and 12 layers x width 256, 384 and 512, 3.5M to 40M parameters, at 4e15, 6e15 and 7.5e15 FLOPs; `scaling_shape_large.yaml`)
  agree. At 7.5e15 three cells of nearly one size, 11 to 12M parameters, put the best aspect near 55: 21 gives 1.638, 64 gives 1.628, 171 gives
  1.646. The nine-cell surface (6 parameters, so 3 degrees of freedom: a summary, not a test) has the best aspect at 50 to 57 for 8M to 12M parameters
  (the grid's formula says 48 to 55) and aspect 64 costing under 0.002 everywhere. Its minimum over size and aspect is at 7.3M, 9.0M and 10.1M
  parameters (aspect 52 to 53) for the three budgets and only 0.0006 below the minimum along aspect 64. With the grid's 3.2M, 4.7M and 5.3M at
  1e15, 2e15 and 2.5e15, the size that minimizes the loss grows as C ^ 0.58 (6M at 3e15, 12M at 1e16), the same as the ladder's direct IsoFLOP
  minima (6.0M at 2.9e15, 12.4M at 1.2e16).

#### MLP size, head size, context length

- Joint fit of the grid's surface and one offset per variant (equal parameters, aspect ratio and compute; positive = worse than the 8/3 MLP and
  head size 64), at 2.5e15 FLOPs: MLP x1 +0.015 +-0.002, x2 +0.002 +-0.003, x4 +0.001 +-0.002, x6 +0.006 +-0.003; head size 32 -0.005 +-0.004,
  128 +0.006 +-0.004. Llama's 8/3 sits on a flat optimum (2 to 4 are the same, 6 is a little worse, 1 is clearly worse); head size makes no
  difference beyond the noise. The MLP offset does not change with the aspect ratio (24 to 128: slopes +0.0015 +-0.003 for x1 and +0.0002 +-0.003 for x4 per doubling), so there is no
  depth x width x MLP interaction to speak of.
- Context length at equal compute (128, 256, 512, 1024 on 4 and 6 layers): a longer window is no better at any range of positions that all the lengths have.
  At 2.5e15 FLOPs, loss minus the 256 window's over the positions 0 to 32 / 32 to 64 / 64 to 128 / 128 to 256: 4 layers, 512: -0.003 / +0.005 / +0.004 /
  +0.014 and 1024: +0.129 / +0.060 / +0.030 / +0.046; 6 layers, 512: +0.019 / +0.029 / +0.033 / +0.043 and 1024: +0.178 / +0.100 / +0.068 / +0.099; the
  128 window is better at the positions it has (-0.07 to -0.01). Two things are mixed in. Attention FLOPs grow with the window, so at equal FLOPs the 1024 window sees 66M tokens
  against 87M for 256 and 92M for 128 (4 layers), which the ladder law prices at about +0.04. And TinyStories documents are short (median 194 tokens, 11% of
  tokens past position 256 of their document, 0% past 1024), so the extra context has nothing to say, and the windows' cold start (positions 0 to 32) comes up
  4x less often per token. This is a property of the corpus; do not carry it to FineWeb-Edu, where the context should be at least 1024 and the comparison redone.

#### The ladder law (constant LR + EMA, 8 sizes of aspect 64, 0.9M to 88M parameters)

Eight sizes (2 to 12 layers at width 64 x layers; parameters counted with the tied 4096-token embedding), each trained once for 29,500 steps
(483M tokens, one pass over the corpus; the larger ones stop at 1e17 FLOPs) at a constant LR with an EMA of 0.99999, so a run's validation curve is
also its loss at every smaller budget. The fit uses the rows from 1e8 tokens on (`cli.py fit-scaling`; `--lr rule` takes only the runs at the rule's LR).

- Law, all eight sizes at the rule's LR: `L = 1.164 + 0.789 N^-0.443 + 0.031 D^-0.780` (N in millions of parameters, D in billions of tokens, FLOPs =
  6.61 N D; 315 rows, rms residual 0.0089; bootstrap over sizes: alpha 0.43 to 0.47, beta 0.65 to 0.87). With 2 to 4 and 6 layers at their best LR from the
  bracket (the rest stay at the rule): E 1.148, A 0.771, alpha 0.443, B 0.040, beta 0.720 (0.63 to 0.80), rms 0.0079. The prediction at 1e17 FLOPs is the same to
  0.004 (1.382 and 1.378): the loss is robust, the split is not (beta is pinned only to about 0.5 to 1.0: with it fixed anywhere in that range the rms residual is
  0.0089 to 0.0091, while the compute-optimal exponent goes from 0.53 to 0.69 and N* at 1e17 FLOPs from 46M to 54M).
- Compute-optimal size from the fit: N* ~ C^0.64 (68% interval 0.59 to 0.66; 0.62, interval 0.58 to 0.64, with the best-LR runs): 5.4M parameters at 3e15 FLOPs (16 tokens per
  parameter), 11.6M at 1e16 (11), 23M at 3e16 (8), 50M at 1e17 (6) (with the best-LR runs: 5.1M, 10.8M, 21M and 45M, 17 to 7 tokens per parameter). From the IsoFLOP minima instead (five sizes per budget, a quadratic in ln N): 6.0M at
  2.9e15, 8.6M at 5.8e15, 12.4M at 1.2e16, 16.1M at 2.0e16, 17.8M at 2.4e16, that is C^0.51 and 11 to 12 tokens per parameter at every budget (with the best-LR runs: 5.4M, 11.4M and 17.7M at 2.9e15, 1.2e16 and 2.4e16, C^0.55, 12 to 15 tokens per parameter). The two
  disagree because the fit's beta is high (0.78); the schedule section below says why the IsoFLOP reading is the better one.
- A wrong size at equal compute, from the fit: twice or half the compute-optimal size costs 0.054 / 0.038 / 0.028 / 0.020 (twice) and 0.046 / 0.033 /
  0.024 / 0.017 (half) at 3e15 / 1e16 / 3e16 / 1e17 FLOPs; 1.5x too big or 1.5x too small costs 0.018 / 0.012 / 0.009 / 0.007.
- The row cut matters (the fit on rows from 3e7, 6e7, 1e8 and 1.5e8 tokens: beta 0.60, 0.68, 0.78, 0.85, exponent 0.57, 0.61, 0.64, 0.66), and so does the
  parameter count: with body parameters (without the embedding, 0.5M of the smallest size's 0.9M) alpha is 0.27 instead of 0.44. Alpha is a property of
  "total parameters at this vocabulary"; with FineWeb-Edu's vocabulary, count both.
- The law is not exact, and its misfit has a pattern: the residuals (observed minus fitted, the rule-LR fit) go from -0.021 over the first third of the 2-layer
  run's rows to +0.012 over the last third, and from +0.010 to -0.014 for the 8-layer run (27M parameters). Small models flatten more late than the
  fit allows and large ones keep falling faster, that is beta depends on size, and part of it is the LR (the rule is too high at 29,500 steps, which the
  six smaller sizes run; the two largest stop at 1e17 FLOPs, 17,700 and 10,500 steps; the fit's rms falls from 0.0089 to 0.0079 once 2 to 4 and 6 layers use
  their best LR). Fits that hold data out miss by up to 0.03 to 0.035 in loss (without the two largest sizes: mean -0.009 / -0.024, worst 0.031 / 0.035;
  the first 2e8 tokens predicting the rest: mean 0.000, worst 0.035), the size of the LR and schedule effects, so the extrapolation past 2.4e16 FLOPs (the
  largest budget with five sizes) is good to about 30% in N.
- The ladder's fixed aspect ratio does not bias this: removing the cost of aspect 64 (from the shape grid) leaves alpha at 0.431 (from 0.443) and the exponent
  unchanged.
- Seeds: the 3-layer size (2.1M parameters) was run with three seeds at the rule's LR. The standard deviation of its validation loss between runs is 0.0104 at 2,000
  steps, 0.0091 at 5,000, 0.0080 at 10,000 and 0.0065 at 29,500 (range 0.013 at the end). Replacing that size's curve by the seed mean leaves the law where it was (alpha 0.443,
  beta 0.780, loss at 1e17 1.3815 against 1.3816, rms 0.0086 against 0.0089); the seed-0 run is 0.007 above the mean over the last rows. Seeds of the 4-layer size were planned
  too, but the run was interrupted (seed 1 stopped at 19,500 of 29,500 steps and seed 2 did not run), so only the 3-layer size has a noise estimate from the ladder.

#### Learning-rate schedule

The ladder's runs are a constant LR with an EMA. Annealing (cosine to zero, no EMA, `scaling_anneal*.yaml`) over the same number of steps gives,
as annealed minus constant-LR + EMA at the end of the run (negative = annealing is better; 12 runs, 3 sizes):

| steps (tokens) | L3, 2.1M |  (x0.5 is 0.015 better than the rule at 29,500 steps, equal at 10,000), 12.2M | L8, 27.4M |
| --- | --- | --- | --- |
| 2,500 (41M) | +0.016 | +0.016 | +0.012 |
| 5,000 (82M) | -0.002 | +0.004 | |
| 10,000 (164M) | -0.022 | -0.010 | -0.003 |
| 20,000 (328M) | -0.042 | -0.028 | |
| 29,500 (483M) | -0.052 | -0.039 | |

The EMA wins on runs of a few thousand steps; annealing wins beyond about 5,000 and the gap keeps growing with the length, and it is larger for
the smaller model (gap = -0.003 - 0.021 ln(D / 1e8) + 0.003 ln(N / 1e7) + 0.005 ln(D / 1e8) ln(N / 1e7), rms 0.0024, where the interaction is 4
standard errors). So the rankings at equal compute among nearby sizes and shapes carry over (they differ by under 0.005 on the grid's runs), but the
law's level, `beta` and the compute-optimal split are those of constant-LR + EMA curves. Adding the fitted gap to every ladder row and refitting
(`beta` from 0.78 to 0.55-0.60, the compute-optimal exponent from 0.64 to 0.52-0.57, N*(1e17 FLOPs) from 50M to 33-37M, which is 11-14 tokens per
parameter instead of 6, and the loss at 1e17 from 1.382 to 1.343-1.358) says an annealed model wants about twice the tokens per parameter the
constant-LR fit gives. The direct
IsoFLOP minima (5.98M at 2.9e15 to 17.8M at 2.4e16 FLOPs, 11 to 12 tokens per parameter throughout, exponent 0.51) agree with the annealed
version. In the measured range (up to 2.4e16 FLOPs), use about 10 to 12 tokens per parameter; the extrapolation to 1e17 is good to about
30% in N whichever way it is fitted.

#### Optimizer pilot (4-layer size)

Weight decay, AdamW beta2, warmup, tokens per step with the LR, gradient clipping and a document mask, at one size (4 layers, width 256, 4.3M parameters,
runs of 3e15 FLOPs; `scaling_wd.yaml`, `scaling_beta2.yaml`, `scaling_warmup.yaml`, `scaling_batch.yaml`, `scaling_batch_edge.sh`, `scaling_beta2_ext.sh`,
`scaling_wd_ext.sh`, `scaling_misc.sh`; `cli.py fit-optim`). Each is read at 1e15, 2e15 and 2.5e15 FLOPs against the shape grid's run of the same size and seed. Loss minus the base
recipe (weight decay 0.1, beta2 0.95, warmup 200 steps, 16,384 tokens per step, LR 2e-3, clipping at 1.0, no document mask); positive = worse. The base cell's
seed noise (3 seeds) is 0.0057, 0.0050, 0.0047 at the three budgets: that is the scale for comparing two different runs. A setting compared with the base cell of its
own seed (same initialization and data order) repeats much more tightly: weight decay 0 gave -0.0099, -0.0102 and -0.0101 at 2.5e15 over three seeds, beta2 0.99 gave
-0.0071, -0.0038 and -0.0045. So here 0.003 is about what a single paired run can resolve, and the single-seed rows below (clipping, mask, warmup 50) say "no effect to about 0.003".

| setting | 1e15 | 2e15 | 2.5e15 | reading |
| --- | --- | --- | --- | --- |
| weight decay 0 (seed 0) | -0.0045 | -0.0082 | -0.0099 | |
| weight decay 0 (seed 1) | -0.0030 | -0.0081 | -0.0102 | each against the base cell of its own seed |
| weight decay 0 (seed 2) | -0.0054 | -0.0084 | -0.0101 | three seeds, the same 0.010 better at 2.5e15: with 6,000 steps there is nothing for it to regularize; retest at the real length |
| weight decay 0.3 | +0.0146 | +0.0267 | +0.0313 | worse, and more so the longer the run |
| AdamW beta2 0.9 | +0.0087 | +0.0087 | +0.0079 | worse |
| AdamW beta2 0.99 (seed 0) | -0.0050 | -0.0069 | -0.0071 | |
| AdamW beta2 0.99 (seed 1) | -0.0018 | -0.0022 | -0.0038 | each against the base cell of its own seed |
| AdamW beta2 0.99 (seed 2) | -0.0030 | -0.0040 | -0.0045 | three seeds, one sign: about 0.005 better (mean -0.005 at 2.5e15), each within the noise |
| AdamW beta2 0.999 | -0.0047 | -0.0045 | -0.0041 | one seed, the same as 0.99 |
| warmup 50 steps | -0.0030 | +0.0004 | +0.0009 | no difference |
| warmup 1,000 steps | +0.0228 | +0.0045 | +0.0024 | worse early, gone by 2.5e15 |
| gradient clipping off | -0.0002 | -0.0007 | -0.0012 | no difference |
| gradient clipping 0.3 | -0.0007 | -0.0011 | -0.0016 | no difference |
| document mask | -0.0007 | +0.0029 | +0.0031 | no difference (TinyStories documents are short: median 194 tokens) |

Tokens per step and the LR (8,192 and 32,768 tokens per step with five and four LRs each, against the base's 16,384 at its 2e-3): the best LR at 2.5e15 FLOPs is
1.2e-3 at 8,192 and 3.2e-3 at 32,768 tokens per step (the rule's 2.0e-3 at 16,384 is in between), that is proportional to batch^0.7 (between square-root and linear scaling). At equal compute the best-LR small batch is a little worse (+0.008 at 2.5e15, 1.5 sigma; at 1e15 it is
0.004 better), and 32,768 tokens at its best LR is 0.003 better than 16,384 (within the noise; its optimum is at the edge of the LRs tried at the shorter budgets), so 16,384 tokens per step is fine.

#### What to carry to FineWeb-Edu

- LR: `2e-3 * (256 / width)` at 16,384 tokens per step with 200 warmup steps and the EMA for the readout; scale it about as batch^0.7 if the batch changes. It is
  about right for runs of 5,000 steps; the longer a constant-LR run, the lower its best LR: at 10,000 steps x0.6 to 0.7 for 2 to 4 layers, at 29,500 steps x0.5 or less for 2 to 6 layers
  (the rule costs 0.015 to 0.021 there). Bracket the LR (x0.35, x0.5, x0.7, x1: x0.5 was the edge here) at the middle size of the new ladder, at the length the
  ladder will run, before running the ladder (here the bracket came after it, and the sizes from 5 layers up were never re-tuned).
- Shape: aspect ratio (width / layers) 40 to 64 for 4M to 90M parameters (the best at the compute-optimal size is 40 to 55 and 64 costs under 0.005 there), MLP 8/3
  (2 to 4 are the same), head size 64.
- Size against tokens: about 10 to 12 tokens per parameter (total, tied embedding included) from 1e15 to 2.4e16 FLOPs, the compute-optimal size growing about as
  C^0.5 to 0.6. A model 1.5x off the optimum costs 0.006 to 0.018, 2x off 0.02 to 0.05. With FineWeb-Edu's vocabulary count total and body parameters.
- Schedule: anneal the real run (cosine to zero beats a constant LR with EMA beyond about 5,000 steps, by 0.01 to 0.05 and more the longer the run), and fit the
  FineWeb-Edu ladder on annealed runs (decay branches off one constant-LR run per size) rather than constant LR + EMA: the constant-LR law has beta 0.78 and 6
  tokens per parameter at 1e17 FLOPs, the annealed-equivalent one beta 0.55 to 0.60 and 11 to 14.
- Context: at least 1024 on FineWeb-Edu (TinyStories positions beyond 256 do nothing); redo the context comparison there. Document mask: no difference at 256 tokens on TinyStories (+0.003, inside the noise); retest it on FineWeb-Edu, where a 1024-token window holds many documents of different lengths..
- Optimizer: weight decay 0.1 (0 was 0.010 better over three seeds at one 4M size over 6,000 steps and 0.3 was 0.031 worse: the effect scales with LR x decay x steps, so retest 0 to 0.1 at the real length), AdamW beta2 0.95 (0.99 to
  0.999 about 0.005 better here, 0.9 0.008 worse; 0.95 is the safe choice at a high LR), warmup 200 (50 the same, 1,000 worse early), gradient clipping 1.0
  (off and 0.3 are the same within 0.002: not a lever here; keep it for stability at a high LR).
- Noise: single-run noise is 0.005, so decide anything under 0.01 with two or more seeds.

### FineWeb-Edu

The study moves to FineWeb-Edu (the `sample-10BT` subset, `--dataset fineweb-edu`: a 32,768-token byte-level BPE, 10,000 documents held out for
validation). What changes against TinyStories, and what the TinyStories results above say to do about it:
- Context 1024 (`--block-size 1024 --micro-tokens 16384`, so the micro-batch stays the step's 16,384 tokens). TinyStories could not say anything about
  context length or the document mask.
- The vocabulary is 8x larger, so the tied embedding is a large share of a small model's parameters (32,768 x width: 8.4M of 11.6M at 4 layers and 256 wide)
  and the output layer a large share of its FLOPs. `--max-flops` counts them; read `fit-scaling` with `--params body` too.
- The learning rate is re-fitted, at the length the runs will have: `scaling_fineweb_lr.yaml` (4, 6, 8 layers x 5 LRs, 10,000 steps), read with
  `uv run projects/gpt/cli.py fit-lr --group fineweb-lr --steps 2500 5000 10000`. On TinyStories the best constant LR fell with the run length
  and the rule from 5,000-step runs was 0.015 to 0.021 too high at 29,500 steps; a bracket of x0.35 to x1.4 is run so that the edge is not the best.
- Then, in this order: the ladder at that LR with annealed branches (so the law is fitted on what real runs do, not on constant-LR + EMA curves), seeds at two sizes, and
  weight decay / beta2 at the real length.

The corpus is built (`prepare --dataset fineweb-edu`, about an hour): 9.98B training tokens in 35 shards (9,662,101 documents, 45.9 GB of text, 0.217
tokens per byte against TinyStories' 0.254, a mean document of about 1,030 tokens) and 10.4M validation tokens (10,000 documents), 18 GB on disk, so any run of the
ladder is a fraction of one pass. It lives in `<DATA_ROOT>/gpt/fineweb-edu/`. `prepare` writes about 45 GB of temporary text shards while it runs (deleted at the end) and about 20 GB of
token shards, so it needs the big disk: `data/` and `runs/` are symlinks to `/mnt/ai/zoo/data` and `/mnt/ai/zoo/runs` (see `CLAUDE.md`), which is where the corpus and the runs live.

### Muon runs on `fineweb-edu-4k` (block 2048, input projection, document mask, window 512, constant LR + EMA 0.999)

The 4,096-token corpus (`prepare --dataset fineweb-edu-4k`; the 13.3B-token build `.builds/tmp7jiof76x` starts with the 3B-token one the early sweeps used, so `--resume` can move onto it). What the sweeps above found, at equal FLOPs:
- **Shape.** The best aspect (width / depth) is 45 to 100 at 12M, 60M and 120M parameters; the thinnest and deepest shapes lose by 0.005 to 0.010, and SmolLM-135M's shape (30 x 576) trails the mid-aspect ones by 0.008 to 0.022.
  14 x 832 (121M) is 0.002 better than 17 x 768 (124M) at every budget from 1e17 to 1e18 FLOPs, with the same slope, and 9% faster per step.
- **Size.** The compute-optimal size grows slowly with the budget: 60M beats 89M at 1e17, they tie at 2.5e17, and 124M beats 89M at 1e18 (by about 0.004).
- **MLP.** A SwiGLU hidden size of about 4 x the width helps by 0.004 to 0.007 at 8 x 384 and 6 x 512.
- **LR.** The best Muon LR at 12 x 640 is 0.7e-3, and for other shapes 0.7e-3 x (640 / width)^1.5 x 0.85^log2(layers / 12); a check at 24 x 448 found it near the best.

The base model is 14 x 832 (Muon 0.46e-3), trained from its 10 tokens per parameter run to 40 (4.84B tokens, `final`), and a decayed copy of it with 0.5B more tokens (`decay`). Bits per byte for the loss sets (lower is better), accuracy for the rest:

| | val | wikitext | pg19 | blimp | arc_easy | arc_challenge | mmlu | hellaswag | piqa | sciq | lambada |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 x 832, decayed, 5.32B tokens | 0.960 | 1.051 | 1.340 | 0.799 | 0.456 | 0.249 | 0.272 | 0.338 | 0.615 | 0.809 | 0.313 |
| 14 x 832, constant LR, 4.84B tokens | 0.987 | 1.079 | 1.370 | 0.796 | 0.436 | 0.233 | 0.255 | 0.320 | 0.615 | 0.794 | 0.296 |
| GPT-2 (124M) | 1.027 | 1.026 | 1.435 | 0.825 | 0.405 | 0.221 | 0.256 | 0.314 | 0.632 | 0.775 | 0.336 |
| SmolLM-135M | 0.871 | 0.933 | 1.194 | 0.799 | 0.556 | 0.287 | 0.286 | 0.432 | 0.684 | 0.855 | 0.385 |
| SmolLM2-135M | 0.870 | 0.894 | 1.093 | 0.805 | 0.584 | 0.291 | 0.296 | 0.437 | 0.680 | 0.849 | 0.436 |

(ARC, MMLU and HellaSwag are `acc_norm`; PIQA, SciQ, LAMBADA and BLiMP are `acc`.)
