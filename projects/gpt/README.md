# GPT

A Llama-style language model (pre-norm RMSNorm, rotary embeddings, SwiGLU, bias-free linears, tied embeddings by default: `--no-tie-embeddings` gives the output projection its own matrix, `--input-proj` adds a dim x dim linear after the embedding lookup),
pretrained on a mix of token corpora (FineWeb-Edu by default; Wikipedia, code, math, books and chat are the other sources; about 5.9M parameters with the defaults). Each source is stored as token
shards. SFT starts from a pretrained checkpoint and trains on assistant replies; reader GRPO follows a selected SFT snapshot. OPD is planned.

| | |
| --- | --- |
| W&B project | `gpt`, groups `pretrain`, `sft` and `grpo` |
| Data | `<DATA_ROOT>/gpt/{raw,tokenizers,tokens}/`: raw text per source, tokenizer sets, token shards per tokenizer, size and source (see "Data pipeline") |
| Local run files | `<RUNS_ROOT>/gpt/<run id>/` |
| Extra dependencies | the `gpt` group (`uv run --group gpt ...`): `torchao` (float8), `lm-eval` (`eval --harness official`), `wandb-workspaces` (`workspace`) |

## Layout

`cli.py` is the only entry point. The files every stage shares are next to it; the rest is grouped by job.

| Where | What is in it |
| --- | --- |
| `cli.py`, `config.py` | the commands, and their flags |
| `model.py`, `pretrain.py`, `data.py`, `datamodule.py` | the network, the pretraining `LightningModule` and its data |
| `loading.py`, `nll.py` | a checkpoint as a bare network, and the fused scoring kernels |
| `prep/` | corpora: download, tokenize, encode, local imports, manifests, config backfills |
| `posttrain/` | SFT, the reader data and its evaluation, GRPO, chat |
| `evaluation/` | the eval suite, the lm-eval harness, synthetic sets, HF baselines, diagnostics |
| `bench/` | the training-step profiler, its sweep and the SWA timings (CSV and JSON only, never W&B) |
| `tools/` | the W&B saved views |
| `notes/`, `sweeps/` | write-ups of finished studies, and the shell scripts that launch runs |
| `tests/` | `cd projects/gpt && uv run pytest -q tests` (kernel tests skip without CUDA) |

```
uv run projects/gpt/cli.py download --source wiki        # raw text of one source, enough for 500M tokens at vocab 4096 (fineweb-edu, wiki, code, math, books, chat)
uv run projects/gpt/cli.py tokenizer                     # one 32,768 BPE on a byte-balanced sample of the sources, and its 4,096 / 8,192 / 16,384 / 24,576 prefixes
uv run projects/gpt/cli.py encode                        # every source with every tokenizer size into token shards
uv run projects/gpt/cli.py pretrain --vocab-size 16384 --mix fineweb-edu=0.7,wiki=0.3   # pretrain; --max-steps, --dim, --n-layers, --block-size, ...
uv run projects/gpt/cli.py sample --ckpt <checkpoint> --prompt "Once upon a time"
uv run projects/gpt/cli.py prepare-evals                 # download the evaluation sets (once)
uv run projects/gpt/cli.py eval runs/gpt/<run id>        # score a run: loss sets, grammar, zero-shot multiple choice (see "Evaluation")
uv run --group gpt projects/gpt/cli.py workspace         # build the W&B saved views: training, evals, lr, tokens (see "W&B workspaces")
```

`cli.py <command> --help` lists a command's flags. Defaults are `--compile` and `--precision bf16-mixed`;
`--no-compile` and `--precision 32-true` for a quick CPU check, `--wandb offline` for no network, `--dev` for a
throwaway run, `--ema 0` for no weight average. The defaults are a constant learning rate (after 200 warmup steps) and EMA 0.999.
The average warms up (its window is about a ninth of the steps so far until it reaches `1 / (1 - ema)` steps), so a short run is not
dominated by the initial weights.

| Command | What it does |
| --- | --- |
| `download` | Streams one source's documents (`--source fineweb-edu`, `wiki`, `code`, `math`, `books` or `chat`; the table under "Data pipeline") into text shards of `--shard-mb` MB: enough text for `--tokens` (500M) tokens at a 4,096 vocabulary, measured with a throwaway BPE on the first `--sample-mb` MB, and a fixed validation set. Wikipedia drops the articles of WikiText-103's validation and test sets. |
| `tokenizer` | Trains one BPE of the largest `--sizes` entry on a sample of `--sample-mb` MB with the `--sources` shares of its bytes (gigatoken), and writes every size as a prefix of it. Records each source's tokens per byte on its validation text at every size. |
| `encode` | Encodes the downloaded sources with every size of a tokenizer set (`--tokenizer`, `--vocab`, `--sources` narrow it) into token shards, every document followed by an end-of-text id. Copies supplied `groups.json` declarations from raw source splits into encoded splits. |
| `describe` | Prints torch's environment (version, devices, dtype, threads), the model of the flags (`--dim`, `--n-layers`, `--ff-mult`, `--aspect`, `--block-size`, ... as `pretrain`), its parameter counts (and, for a mixture of experts, the active ones) and training FLOPs per token, the torchinfo summary of the network (as `pretrain` prints it, one level deeper: the attention and MLP of each block) and one forward pass on CPU. No corpus and no training: `--vocab-size` (4096 by default) stands in for the corpus's. |
| `pretrain` | Trains on a mix of encoded sources (`--tokenizer`, `--vocab-size`, `--mix a=0.6,b=0.4`: the weights are the shares of a batch's windows, and `--val-sources` picks the texts it is scored on). Takes the end-of-text id from the corpus. Checkpoints the best by `val/loss`. `--aspect A` sizes the model by `--n-layers` alone (width = A x layers), `--max-flops C` trains to a compute budget (steps = C / (FLOPs per token x `--global-batch`), at most one pass over the corpus), `--tokens-per-param R` trains to R tokens per parameter instead (steps = R x parameters / `--global-batch`, capped the same way; the parameters are the total with the tied embedding, as the tokens-per-parameter figures below count them, and for a MoE the ones a token uses; not together with `--max-flops`), and `--lr-width-exp p` scales the peak LR by `(256 / width) ** p`, so one learning-rate rule covers a ladder of sizes. |
| `sample` | Continues a prompt from a checkpoint (the EMA weights when the run had `--ema`). `--temperature 0` is greedy; `--repetition-penalty` > 1 discourages tokens already in the text. The tokenizer is the checkpoint's own (`--tokenizer` and `--vocab-size` in its config). |
| `prepare-evals` | Downloads the evaluation sets that are not in the HF cache (WikiText, PG-19, MMLU, ...) and saves the FineWeb-Edu validation documents' URL and edu score (`raw/fineweb-edu/validation/docs.json`) for the per-slice losses. |
| `eval` | Scores checkpoints (run directories: their `last.ckpt`, EMA weights) on the evaluation suite below, offline; writes keyed reports in `eval/` and `eval/<task>/<metric>` to the run's W&B summary (full evaluations only). |
| `synth` | Builds the synthetic evaluation sets from one source's validation split (`--tokenizer`, `--vocab-size`, `--source`, `--n 500` items, `--seed`, `--block-size 2048`, `--show 5` items printed to read, `--out` for another directory): JSONL files and a `manifest.json` with their SHA-256s. No model or hand labels are involved. |
| `baseline` | Scores a GPT-2-style Hugging Face model (`--model openai-community/gpt2`, from the HF cache) on the text tasks, with the same items and scoring as `eval`, for comparison: `--tasks`, `--limit`, `--limit-tokens`, `--synth` (the synthetic sets' directory), `--out` (`baseline.json`, saved after each task). Skips `val`, `synth_copy` and `synth_loop`, whose data are in our tokenizer or corpus. Accuracies and `bpb` compare across tokenizers; a per-token loss does not. |
| `diagnostic` | Offline development diagnostics of one checkpoint (see "Offline development diagnostics"). |
| `import-sources` | Imports audited local JSONL sources, listed in a JSON `--manifest`, as raw corpora with provenance groups. |
| `context-documents` | Writes the small synthetic prose pilot as JSONL (see "Corpus manifests and new training stages"). |
| `corpus-build`, `corpus-verify` | Freezes the identity of an encoded corpus, and checks it and its one-pass capacity (same section). |
| `backfill-pretrain` | Previews, or with `--apply` writes, the missing fields of old pretrain runs' `config.json` (`--run-ids`; keeps a backup). |
| `profile`, `benchmark` | Synthetic training-step timings on CUDA, one configuration or a sweep over batch sizes (see "Synthetic training-step profiling"). |
| `swa-perf` | Sliding-window study timings of a run (`--run-id`), written to `perf.json` under `$ROOT/evals/`. |
| `figures` | Redraws the figures of `notes/scaling-study.md` and prints its tables, from the runs on disk. |

Logged metrics: `train/loss`, `train/tokens_seen` and `train/flops` (cumulative over all devices; `flops` counts
matmul FLOPs at the full context, see `Config.train_flops_per_token`), `val/loss/<source>` and `val/bpb/<source>` (bits per UTF-8 byte,
comparable across tokenizers) for every validation source, `val/loss`, `val/bpb` (their means weighted by the mix) and `val/bpb_mean` (the plain mean, which weighs the texts the same in every mix), `val/tokens_seen` and `val/flops` (the totals again, logged with the validation metrics so they can be the x-axis of a `val/` plot), and a text sample at every validation (`samples`), plus the shared `lr-`, `perf/` and
`stats/` groups. There is no test split in these corpora: validation picks the checkpoint and is the final score. The validation set is
`--val-tokens` tokens (2M) of evenly spaced windows of each source's validation split, the same in every run whatever the micro-batch, so runs are comparable. Validation runs `--val-every` (250) steps apart at first, then each time the step count has grown by `--val-growth` (0.2) instead, so a long run validates less often as it goes and the last step is always validated (`--val-growth 0` is the fixed interval). The
run's config in W&B also has `n_params`, `n_params_body` (outside the embedding), `flops_per_token` and `peak_lr`.

Files:
- `cli.py`: the one entry point; each command is a short function.
- `config.py`: `Config` (the model, optimization and evaluation fields on top of `zoo.training.RunConfig`), and one config per other command (`DownloadConfig`, `TokenizerConfig`, `EncodeConfig`, `DescribeConfig`, `SampleConfig`, `PrepareEvalsConfig`, `EvalConfig`, `SynthConfig`, `BaselineConfig`).
- `model.py`: `Block`, `Llama` and its KV-cache `generate`, shared by every stage. It maps the `Config` onto the layers of `zoo.nn` and composes them.
- `src/zoo/nn/` (for any project): one module per layer, each a plain `nn.Module` with explicit arguments: `norm` (RMSNorm), `rope`, `attention` (multi-head, with the QK norm, output gate and value residual), `mla`, `deltanet`, `mhc`, `ngram` (hashed n-grams and smear), `registers`, `value_embeddings`, `masks` (causal, document and window), `mlp` (SwiGLU) and `moe` (experts and the DeepSeekMoE router).
- `pretrain.py`: `LitGPT`, the pretraining `LightningModule`.
- `data.py`: the data locations, special tokens, and `MixWindows` / `mix_plan` (a mix of sources as one dataset).
- `datamodule.py`: `GPTData`, the `LightningDataModule` (shuffled windows, one validation loader per source). Apart from `data.py` so that commands that do not train never import Lightning.
- `prep/prepare.py`: `SOURCES` (a new source is one more entry) and the three stages: `download_source`, `train_tokenizers` (with `truncate_bpe`) and `encode_source`.
- `sweeps/shapes.sh`: pretrains a ladder of sizes at a fixed aspect (`--aspect 64`, width = 64 x layers; 1 to 12 layers, 1.1M to 126M parameters) on `fineweb-edu-5b` at vocabulary 16,384, each for 20 tokens per parameter, with the document mask and a 2,048-token context (`--micro-tokens 16384` keeps the micro-batch at the step's 16,384 tokens: 8 sequences), named `shapes-a64-l<layers>-t20-b2048`, with the peak LR `2e-3 x (256 / width)` (`--lr 2e-3 --lr-width-exp 1.0`). At 20 tokens per parameter, 14 layers is the last size that fits in one pass over the 5.1B tokens (16 would be capped).
- `sweeps/anneal.sh`: a diagnostic: the `shapes.sh` ladder up to 8 layers again with a cosine LR decay to zero (`--lr-schedule cosine --min-lr-ratio 0`) and everything else equal, named `anneal-a64-l<layers>-t20-b2048` (group `anneal`): constant LR with the EMA against an annealed run of the same tokens. A decaying schedule depends on the planned length, so these runs cannot be continued; the ladder uses `lr.sh`'s trunk and cooldown instead.
- `sweeps/lr.sh`: the peak-LR bracket at 6 and 8 layers, in trunk-and-cooldown form: the width rule's `--lr` (2e-3 at width 256) times 0.5, 0.7, 1.0 and 1.4, each as a constant-LR trunk to 16 tokens per parameter (`lr-a64-l<layers>-t16-b2048-x<multiplier>-trunk`, which stays extendable by `--resume`) and a branch that resumes its last checkpoint and decays the LR linearly over the last 20% of the steps, to 20 tokens per parameter (`lr-a64-l<layers>-t20-b2048-x<multiplier>`, group `lr`). `LAYER_LIST` and `MULT_LIST` pick the cells (default `"6 8"` and `"0.5 0.7 1.0 1.4"`), `FP8=tensorwise` runs them in float8 (the names end in `-fp8`, to set against the bf16 cell of the same name), `SEED=n` sets the seed (names end in `-s<n>` unless it is 0), `TPP=n` the budget in tokens per parameter (default 20; the trunk gets 0.8 of it), `GROUP` the W&B group and name prefix (default `lr`), `DRY=1` prints the commands.
- `sweeps/tpp.sh`: how long to train a size: `lr.sh` cells (trunk and 20% cooldown, x0.7 of the width rule's LR) at 5, 10, 20 and 40 tokens per parameter for 4 and 6 layers, named `tpp-a64-l<layers>-t<tokens per parameter>-b2048-x0.7` in group `tpp`; the 6-layer, 20-token cell is the bracket's x0.7 cell. `DRY=1` prints the commands.
- `sweeps/moe.sh`: does a mixture of experts change the scaling rate? `lr.sh` cells (a constant-LR trunk and a 20% cooldown branch) of DeepSeekMoE models at the dense ladder's active size: `--moe-top-k 3 --moe-shared 1 --moe-expert-mult 0.25`, so 1 + 3 experts of a quarter size are one dense MLP wide and the active parameters and FLOPs per token equal the dense model's within 0.5%. The runs take the dense model's steps (`--max-steps`, not `--tokens-per-param`, which counts the router's parameters too), so tokens and data order match, and are named `moe-a64-l<layers>-e<experts>k3s1-t<16 or 20>-b2048-x<multiplier>[-aux<weight>][-trunk]` in group `moe`. `CELLS` picks the cells as `layers:experts:LR multiplier:aux weight` (default: 4, 6 and 8 layers at 32 experts, then at 6 layers the LR x0.5 and x1.0, 8, 16 and 64 experts, and the balance-loss weight 0.01); `TPP`, `GROUP` and `SEED` as in `lr.sh`; `DRY=1` prints the commands. The W&B view `MoE vs dense` compares these runs with the dense ladder.
- `sweeps/common.sh`: what the sweep scripts share. `evaluate NAME` scores the finished run of that name on the quick evaluation suite (`cli.py eval --quick`, about a minute, saved in `<run>/eval/` and not logged to W&B), so every model of a sweep, the trunk and the branch of each `lr.sh` cell included, is evaluated by default: `EVAL=full` scores the full suite instead (logged to W&B), `EVAL=off` skips it. `run_dir NAME` is the newest run folder of a name.
- `src/zoo/kernels/rmsnorm.py`: an experimental fp32 training RMSNorm in Triton, installed by `profile --fast-norm`.
- `src/zoo/kernels/gmm.py` (shared with `projects/dit`): the Triton kernels behind `--moe-impl triton` (`auto` on CUDA with bf16): a grouped GEMM and the fused routed MLP of a layer (gather, SwiGLU experts, weighted combine) with their backward passes, as custom ops. Imported only by a model with experts.
- `evaluation/evals.py`: the evaluation suite behind `prepare-evals` and `eval` (the `Scorer` over a checkpoint, one function per task).
- `tools/workspace.py`: the W&B saved views behind `workspace` (built with `wandb-workspaces`, in the `gpt` uv group).
- `notes/`: write-ups of finished studies, kept short (tables and figures over prose). `scaling-study.md` is the dense scaling ladder and the MoE comparison; `figures.py` redraws its PNGs into `notes/assets/` and prints its tables from the runs on disk (CPU only: `uv run --group gpt projects/gpt/cli.py figures`). The run names in it belong to that study.
- `loading.py`: `load_scoring_model`, a checkpoint (its EMA weights) as a bare network on the GPU, without Lightning: the file is memory-mapped and the weights are copied straight into a network built on the device. Importing `cli`, `evaluation.evals`, `loading` or `nll` loads none of Lightning, torchvision or `torch._dynamo` (a test checks it): a cold `eval` of one model starts in about a second and a half.
- `nll.py`: the fused scoring kernels: `nll_hits` (one kernel multiplies tiles of the bf16 classifier by the hidden states and folds each tile of logits into a running softmax, so the logits are never written; `nll_hits_unfused` is the plain matmul plus a pass over its logits), `fuse_norms` (each RMSNorm as one Triton pass, the residual adds folded into the norms after them, and each dense SwiGLU's gate and up projections as one dual-GEMM kernel with `silu * up` as its epilogue, so the two intermediates are never written) and `fused_rope` (the rotary embedding, scoring only). `fuse_norms` leaves a network alone when it uses an architecture option that `config.VARIANTS` does not mark `fused_scoring`.
- `evaluation/harness.py`: EleutherAI's lm-evaluation-harness on our model, for `eval --harness official`: `ScorerLM` is `evaluation.evals.Scorer` behind the harness's `LM` interface (log-likelihood requests only), and `run_official` runs the tasks both suites have and returns results shaped like ours. `lm_eval` is the `gpt` dependency group (`uv run --group gpt ...`).

Notes:
- **Shards.** Text goes to temporary shards of `--shard-mb` MB and tokens to `--shard-tokens` tokens per `.npy`
  shard, so RAM stays bounded whatever the corpus size. `zoo.data.text.Shards` reads them as one array.
- **Rebuilds.** Every stage writes to a temporary path and renames it into place when it is complete, so a failed run leaves nothing half built and `--force` replaces a stage whole.
  A checkpoint records its tokenizer, vocabulary and mix; sources and tokenizers must not be rebuilt while a run that resumes from one is still wanted.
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
- **Experimental attention.** `--attention mha` is the default standard multi-head attention; `--attention mla`
  uses compressed KV latents (`--kv-rank 128`) and a shared rotary key (`--rope-dim 32`, positive, even and
  at most the head dimension). MLA caches the latent and rotary key during generation, then expands the latent
  to keys and values; it is not an absorbed-matmul decoding implementation. `--attn-gate` adds a learned
  sigmoid output gate per head, and `--qk-norm` applies parameter-free per-head RMS normalization to queries
  and keys. Both default off and work with either attention type; they change the model, so compare runs
  with the rest of the configuration and data held fixed.
  For a 12-layer local/global comparison, `--global-layers 4,8,12 --window 512 --doc-mask` makes those
  three layers global and the rest local, all respecting document boundaries. `--fast-doc-mask` opts into
  an alternative CUDA document BlockMask builder when document masking is enabled; other cases use the
  ordinary path. It conservatively marks candidate 128-token blocks and applies the token predicate within
  them. Measure correctness and throughput on the target setup rather than assuming a speedup.
- **Experimental EMA and embedding split.** `--fast-ema` caches tensor lists for the same foreach EMA
  operations when eligible, rebuilding the cache when tensors change and otherwise falling back to the
  ordinary update; it is off by default. `--untie-step N` splits tied input/output embeddings after N
  optimizer steps (0 disables it), and requires initially tied embeddings. Checkpoints preserve whether
  the split has happened; scoring loads the matching state. Use `--no-tie-embeddings` for an untied model
  from the start. The standalone profiler does not support nonzero `--untie-step`.
- **Experimental architecture fields.** `--register-count` adds learned register tokens;
  `--register-every 0` uses a prefix only, while a positive interval adds slots as well as the prefix.
  `--delta-net-layers` is a comma-separated list of 1-based layer numbers. `--mhc-streams` and
  `--mhc-iters` configure multi-stream residual connections and their iterations. `--ngram-order` and
  `--ngram-buckets` configure hashed n-gram embeddings; `--smear` enables token smearing.
  `--value-residual` enables value residuals with MHA only. Separately, `--value-embeddings` adds
  alternating token-conditioned per-head V embeddings (MHA only, without registers or delta-net layers).
  These are experimental model changes;
  compare them separately and do not assume a throughput or quality improvement.
- **Adding an architecture option.** Write the layer as a module of `src/zoo/nn/` with explicit arguments, add its fields to `Config`, build it in `model.py`, and register it in `config.VARIANTS` (its fields, when it is on, whether the fused scoring handles it, and what the FLOP count omits). The resume and midtrain checks, `fuse_norms` and the FLOPs note read that table. `tests/test_options.py` then wants an example of it, and checks that `projects/interp` refuses its checkpoints.
- **Fused AdamW.** `--optimizer fused_adamw` selects PyTorch's fused update for single-GPU CUDA pretraining with `--precision bf16-mixed`. There is no loss scaling in this mode. The module applies the same global gradient norm clip after accumulation, before the update. Standard `adamw` remains the default. Fused and ordinary updates may differ numerically; start a fresh run and keep the same optimizer on resume.
- **Muon.** `--optimizer muon` trains the 2D matrices inside the blocks (except a mixture of experts' routers) with Muon at `--muon-lr` (AdamW units, torch's `match_rms_adamw`;
  0 = `--lr`, momentum `--muon-momentum`), and the embedding, input projection and norms with AdamW at `--lr`.
- **W&B sweeps.** A sweep over a boolean flag (`--val-by-pos`, `--doc-mask`) needs `${args_no_boolean_flags}` in its `command`: tyro takes a bare `--flag`, not `--flag=True`.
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
  - *Dispatch.* `--moe-impl auto` runs the routed experts as `zoo.kernels.gmm`'s Triton kernels on CUDA with bf16 (`triton` forces it; bf16 or fp16): the whole routed MLP of a layer, fused. The (token, k) slots are sorted by expert and the experts' rows
    are gathered while the first matmul loads them (no copy of the tokens per expert), where one kernel computes the gate and up projections on the same tile and `silu(g) * u` as its epilogue; the down projection is a grouped GEMM on the rows as
    they are (no padding, no token dropped); and one gather kernel weights and sums each token's `top_k` rows. The backward pass is the same shape: the down projection's input gradient gathers the output's gradient rows as it loads them (scaled by the routing weight afterwards), with the silu backward as its epilogue and the routing
    weight's gradient from the same accumulator, so the combine's backward is never written out and the down projection's output is not kept; the tokens' gradient is a gather-sum over each token's slots (not a scatter-add). The group offsets stay on the device, a program finds its expert by scanning them, and the grid is an upper bound
    on the tiles, so nothing syncs with the host, no shape depends on the routing, and the layer compiles into a CUDA graph like a dense model. Elsewhere (CPU, MPS, fp32) `auto` loops over the experts, which is slow (a host sync per layer; it runs
    eagerly even in a compiled model) but gives the same numbers (the tests check their values and gradients against each other and against a per-token reference). `--moe-impl grouped` is torch's `grouped_mm` (CUDA, bf16, tokens padded to
    16 rows): one cutlass kernel on Hopper and datacenter Blackwell (not measured here), but on an RTX 5070 Ti (sm_120) a loop of one GEMM per expert and a copy of the group offsets to the host, so 32 launches and a sync per call, 45 calls a step, and
    no CUDA graph (a `RuntimeError` in the first forward); a MoE model with `grouped` or `loop` compiles without CUDA graphs. At L6, 32,768 tokens a step, 32 experts (top 3, 1 shared), on the 5070 Ti, a training step took 91.5 ms with `grouped`,
    78.2 with a Triton grouped GEMM alone, 72.3 with the first fused kernels and 68.9 with the final ones (a synthetic-token benchmark of the compiled step, which reproduces the real runs' speeds within 7%); dense is 62.4. The last 3.4 ms came from the launch
    order of the tiles (the activations are larger than L2, so the column tiles of a row tile run together and read them once, which made the GEMMs 1.2-1.5x faster), the gathering backward above and returning the routed output in the compute dtype (the caller rounds to it anyway,
    and it halves the gradient the backward gathers). The tile of each kernel and its launch order (`zoo.kernels.gmm.TILES`) were swept on routing skewed like a trained model's (the busiest expert at about twice the mean load), where the best tiles are smaller than on uniform routing.
    The kernels reach 84-90 TFLOP/s on the expert shapes, the card's practical peak being 98. A fused kernel rounds differently from the unfused `loop`/`grouped` ops, so a token whose top-k routing scores nearly tie can pick different experts (about 0.1% of tokens in a randomly initialised
    model, whose router is near uniform; the loop and `grouped` each differ from an all-fp32 model on about 0.5%, the fused kernels on 0.46%); compare implementations on a trained checkpoint or a seeded tiny model, not on gradients of a random one.
  - *Optimizer.* The routed experts are stacked 3D tensors and torch's Muon takes 2D matrices only, so with `--optimizer muon` they, and the routers, train with AdamW at `--lr` (weight-decayed, like the embedding);
    the attention, dense MLPs and shared experts use Muon. `--lr` then matters for most of a MoE model's parameters, unlike in the dense Muon runs.
  - *Not included.* DeepSeek-V2's device-limited routing and device-level balance loss (one GPU), and DeepSeek-V3's sigmoid gate with bias-based load balancing (no balance loss).
- **Batches.** A step is `--global-batch` tokens (16,384); `--batch-size` is the per-device micro-batch in sequences and gradient accumulation makes up the rest (it must divide evenly). `--micro-tokens N`
  sets `--batch-size` from a token count instead (`N // block_size`, at most the step), so a sweep over `--block-size` or `--global-batch` keeps one micro-batch size in tokens and, with `N` the step, no accumulation. CUDA graphs
  cannot accumulate gradients (the next replay overwrites the previous micro-batch's gradient tensors), so a run that accumulates compiles without them (`compile_(..., cudagraphs=False)`, automatic here): the same
  numbers, a little slower. Windows are consecutive, shuffled each epoch; a run is usually under one epoch, so `--max-steps` ends it (`--epochs` is -1).
- **FP8.** `--fp8 tensorwise` swaps the Linears of the transformer blocks for torchao's `Float8Linear` (dynamic per-tensor scaling, float8 matmuls forward and backward, the weights kept in their own precision; CUDA only, `uv run --group gpt`).
  Routers, modules named `gate`, and linears whose dimensions are not multiples of 16 are excluded; FP8 is an
  experimental numerical choice, not a guaranteed end-to-end speedup.
  The embedding, the output projection, the routers and the attention scores stay bf16, and the checkpoint keys do not change, so a plain network loads it. On the RTX 5070 Ti (16,384 tokens per matmul, compiled, forward and backward of one block's seven Linears)
  float8 against bf16 is 1.11x at width 512, 1.34x at 640, 1.53x at 768, 2.4x at 2048 and 2.7x at 4096; the `rowwise` recipe is slower than bf16 at 512 to 768 (0.4x to 0.6x), so only `tensorwise` is offered.
  It pays from about width 640. At 6 layers (width 384), 24,750 steps, LR x0.5 of the width rule, float8 ended 0.008 to 0.010 above bf16 in validation loss on the same seed and 0.003 to 0.004 above a bf16 run on another seed, while the two bf16 seeds differ by 0.004 to 0.007: no cost can be told from the noise, and one of up to about 0.01 cannot be excluded. It ran 1.11x faster there. Wider sizes are not tested.
  A short run cannot show the effect: two identical bf16 runs (4 layers, the width rule's LR, same seed) ended 2,000 steps at validation losses 4.85 and 4.52. Compare at the full length, at an LR below the rule's, against a repeat of the bf16 run for the noise.
- **Multi-GPU.** `--devices N` trains with DDP. It is wired up but not yet tried.

### Dec 21 sliding-window attention study

The SWA study compares local/global attention with document boundaries, including prefix-register
visibility. `--persistent-prefix` is a boolean, off by default: with prefix-only registers
(`--register-count > 0`, `--register-every 0`), local layers can also attend to prefix registers
beyond their window, within the same document.

The planned continuation branches are T20 → T40 → T50 and T40 → T80 → T100, where T is
tokens per parameter. `--resume` restores training state and data order; restarting from a cooled
checkpoint returns the LR to the configured peak before the new branch's cooldown. These are
study branches, not evidence of an improvement.

### Synthetic training-step profiling

`cli.py profile` (`bench/profile_training.py`) is an opt-in CUDA-only synthetic benchmark, not an end-to-end training run. For example:

```bash
uv run --group gpt projects/gpt/cli.py profile --run
uv run --group gpt projects/gpt/cli.py profile --run --model.fast-doc-mask --model.fast-ema --trace-steps 3 --trace-path runs/gpt/trace.json
uv run --group gpt projects/gpt/cli.py profile --run --fast-norm
uv run --group gpt projects/gpt/cli.py profile --run --model.no-compile
```

The default model uses 12 layers, context 2048, document masking and tensorwise FP8; use `--model.*` flags
to change it (for example `--model.fp8 off`). It times synchronized windows after warmup on a fixed pool
of synthetic GPU-resident batches and reports timing, memory, config and environment as JSON. It excludes
the data loader, Lightning loop, logging, validation and checkpoints; its geometric synthetic document
lengths are not a corpus distribution. A trace is captured separately after timing and must use a new path.
The reported compile and CUDA graph fields are requests, not proof of replay or kernel selection; inspect the
trace. Profiling executes optimizer steps on random weights and requires explicit `--run`.
`--fast-norm` installs experimental training RMSNorms before compilation; this CUDA synthetic benchmark
does not establish end-to-end training speed or corpus behavior. `--model.no-compile` is the eager
network control.

For a serial batch sweep, use a fresh output directory. Omit `--run` to print the commands.

```bash
uv run --no-sync --group gpt projects/gpt/cli.py benchmark --run --batches 8 12 16 20 32 --ablations --telemetry --output runs/gpt/l12-profile
uv run --no-sync --group gpt projects/gpt/cli.py profile --run --model.loss cce --steps-per-window 6 --trace-steps 2 --trace-path runs/gpt/l12-trace.json
```

Each case starts a new process, including after CUDA OOM. `report.jsonl` records status, measured
optimizer steps and tokens, medians, memory and the whole steps that fit `--budget` tokens (default
2.5B, before validation-interval rounding or corpus limits). The budget is a projection. Each batch
uses **one** micro-batch per step, so the number of tokens per update changes. `--ablations` adds
individual batch-8 comparisons and fused AdamW at batch 16. `--fused-adamw` selects the PyTorch fused backend in this harness
after manual gradient clipping. For the Lightning path use `--optimizer fused_adamw`.
The profiler reports Unix timestamps for aligning telemetry, Dynamo counters during timing, and
for `.json` traces the union of CUDA kernel intervals from first kernel start through last kernel end.
This fraction measures gaps in GPU work; it cannot tell how fully each kernel uses the SMs.
On a single-GPU host, `--telemetry` samples `nvidia-smi` every 250 ms and reports the process
and timed-window means separately. Samples can overlap because the driver averages internally.

Local measurement (RTX 5070 Ti 16 GB, 300 W, torch 2.15.0+cu132, torchao 0.18.0, Triton 3.9.0,
CCE 25.9.3): 125,848,320 parameters, compiled FP8, CCE, AdamW, gradient clipping and EMA 0.999.
Ten untimed warmup steps, then five windows of six optimizer steps each. Memory is peak PyTorch
**reserved** memory during timing; live allocations alone miss CUDA graph pool capacity.

| Sequences | Tokens/step | Median ms/step | Tokens/s | Reserved GiB | Steps in 2.5B tokens |
|---:|---:|---:|---:|---:|---:|
| 8 | 16,384 | 144.72 | 113,214 | 7.38 | 152,587 |
| 12 | 24,576 | 215.30 | 114,148 | 9.85 | 101,725 |
| 16 | 32,768 | 277.71 | 117,994 | 12.26 | 76,293 |
| 20 | 40,960 | 340.99 | 120,121 | 14.72 | 61,035 |
| 32 | 65,536 | OOM in warmup | — | — | 38,146 |

At batch 16 setup and warmup took 60.1 s, versus 8.34 s of timed steps. Utilization averaged
18.6% across the process and 99.7% over the 33 timed samples. A separate two-step batch-8 trace
showed four CUDA graph launches, with kernels active for 99.35% of their span. Per step, the
two main FlexAttention kernels totaled 19.22 ms, CCE forward/backward 15.96 ms and the AdamW
GPU annotation averaged 13.08 ms. This only diagnoses steady synthetic steps.

At batch 8, fused AdamW saved 8.01 ms/step (136.71 ms, 119,844 tokens/s, +5.9%).
At batch 16 it took 269.66 ms (121,517 tokens/s, +3.0%, 11.94 GiB reserved).
The individual fast EMA (144.96 ms, 113,022 tokens/s) and fast document mask (146.77 ms,
111,628 tokens/s) trials showed no speedup. Switching the block linears from FP8 to BF16
gave 203.09 ms/step (80,674 tokens/s). Each is one process with the same timing protocol;
small differences can reflect run-to-run variation. No training-quality comparison was made.

**Cached FineWeb-Edu, Lightning training loop.** On the same GPU, the L12 settings above with
four data workers, clipping at 1.0, and the usual logging calls and statistics gave:

| Sequences | Tokens/update | AdamW tokens/s | Fused AdamW tokens/s |
|---:|---:|---:|---:|
| 8 | 16,384 | 104,865 | 110,439 |
| 16 | 32,768 | 111,646 | 114,737 |

Each rate uses the total time of two synchronized windows (1,966,080 tokens combined) after
20 warmup steps, with other timing experiments between the windows. Windows have equal token
counts but do not sample identical data offsets. GPU utilization averaged 98.5–99.4% in these
windows. Dev mode excludes W&B, checkpoints and validation here. Faster throughput at batch 16
comes with half the optimizer updates at equal tokens; convergence has not been compared.
Use batch 8 with fused AdamW to keep the original step budget for a new run. Short logging
and parameter-statistics ablations showed no clear improvement, so both remain enabled.

The current user-measured synthetic L12 baseline was **144.802 ms/step, 113,147 tokens/s** versus
**161.062 ms/step, 101,725 tokens/s** with fast norm, fast document mask and fast EMA combined.
Both used a compiled network, CCE and FP8. This measurement favors the baseline on that setup, not
necessarily others; it is not a training-quality comparison. Keep defaults until individual ablations
and target-workload measurements support a change.

`sweeps/architecture.sh` prints reproducible profiler commands without executing them by default:

```bash
bash projects/gpt/sweeps/architecture.sh --fast-norm --fast-doc-mask --fast-ema --fast-combined
bash projects/gpt/sweeps/architecture.sh --run --kernels --out runs/gpt/kernels
bash projects/gpt/sweeps/architecture.sh --all
bash projects/gpt/sweeps/architecture.sh --run --mla --local --out runs/gpt/architecture
bash projects/gpt/sweeps/architecture.sh --run --value-embeddings --out runs/gpt/value-embeddings
bash projects/gpt/sweeps/architecture.sh --run --large-batch --large-micro --out runs/gpt/large-batch
```

Use `--help` for individual cells; each selection includes the MHA baseline. `--kernels` selects
the three individual fast paths and their combination. `--all` excludes the explicitly selected
`--moe` and `--mhc` cells: both are full L12 models and may require substantial GPU memory.
Other cells vary attention, local/global layers 4,8,12, QK normalization, gate,
16 prefix registers or 4 registers every 128 positions, value residual, value embeddings, n-grams,
smear, delta-net layers, or batch size. The batch cell halves the micro-batch while keeping the global batch fixed,
so it introduces two-micro-batch gradient accumulation compared with the baseline's single
8-sequence micro-batch. `--large-batch` instead doubles the global batch to 32,768 tokens while
retaining an 8-sequence micro-batch (two accumulated micro-batches); `--large-micro` uses the same
32,768-token global batch in one 16-sequence micro-batch and can require substantially more memory.
Neither large-batch cell is selected by `--all`. CUDA graphs are disabled with accumulation to avoid
overwriting accumulated gradients, so these cells also compare different graph eligibility. The script creates a **new**
output directory only with `--run`, refuses to reuse one, and writes one stdout JSON file per cell;
errors remain on stderr and a failed cell stops the sweep. The model's effective sequence length and
memory requirements can change with registers. The default profiler flags remain unchanged; dry-run
commands show every override. Compilation and CUDA graph fields report requests, not proof of graph
replay: use a separately captured trace to verify it. These are synthetic optimizer steps, not a
training run or a substitute for corpus-based evaluation.

### Corpus manifests and new training stages

`prep/corpus_manifest.py` (`cli.py corpus-build` and `corpus-verify`) freezes the encoded artifacts and checks conservative one-pass mixture capacity.
Its JSON spec has `target_tokens` (default 50 billion) and `sources`, mapping each source name to
`root`, `revision`, `license` and `category`. Each source root needs `tokenizer.json` and `train` and
`validation` splits with `meta.json`, token shards and a nonempty `groups.json` list of unique,
globally comparable provenance group IDs supplied by the data builder.

Example spec shape (use the actual encoded corpus root and provenance):

```json
{"target_tokens": 50000000000, "sources": {"fineweb-edu": {"root": "/mnt/ai/zoo/data/gpt/tokens/base-16384/fineweb-edu", "revision": "…", "license": "…", "category": "web"}}}
```

```bash
uv run projects/gpt/cli.py corpus-build --spec <spec.json> --out <new-manifest.json>
uv run projects/gpt/cli.py corpus-verify --manifest <manifest.json> --spec <spec.json> --mix fineweb-edu=1 --vocab-size 16384 --block-size 2048 --global-batch 16384 --max-steps 100
```

Build refuses to overwrite a manifest. Verification hashes the tokenizer, metadata, group declarations
and shards, checks source identities, declared group overlap and duplicate training shards, and checks
both the manifest target and requested budget against one-pass capacity. A parent can be checked with
`--parent-ckpt <checkpoint>`; its saved manifest must remain accessible and identity-matched. Provenance
groups are declarations, **not** semantic deduplication or benchmark-decontamination guarantees.
Existing download/encode commands do not by themselves establish those group declarations; supply them
from a suitable data builder before manifesting.
The verify `--vocab-size` must match the encoded tokenizer directory; this example uses 16,384.

`pretrain --midtrain <parent.ckpt> --corpus-manifest <manifest.json>` starts a new stage from the
parent's **live network weights**, not EMA weights. Architecture and token identity settings must match;
optimizer, scheduler, EMA, progress and data order start fresh. The manifest preflight also checks parent
and child tokenizer identity and declared stage separation. This differs from `--resume`, which restores
training state and continues the same data order; a manifest's digest is saved and checked on resume.

`cli.py import-sources --manifest <sources.json>` imports audited local sources (`--help` lists its flags). FineWeb-Edu's `sample-100BT`
contains the `sample-10BT` config used by `fineweb-edu` and `fineweb-edu-5b`; do not mix these nested sources.
`download` fetches `fineweb-edu-5b`, `fineweb-edu`, `wiki`, `code`, `math`, `books` and `chat` (it refuses `fineweb-edu-100bt`,
whose revision it cannot pin: import that one from local files); `tokenizer` and `encode`
then prepare tokenizer sets and shards as described above. These commands may download or write substantial data.
Standard Hugging Face downloads do not provide provenance `groups.json`; encode only copies declarations
when a suitable source builder has supplied them.
Separately, `cli.py context-documents --output <new.jsonl> --count 24 --seed 0` is an optional local synthetic
prose pilot: at most 48 short documents across three families and two patterns per family, with provenance.
It never overwrites its output and is deliberately repetitive, not a large-run corpus generator or an
integrated source-preparation pipeline.

## Evaluation

### Offline development diagnostics

`diagnostic` probes question, evidence and order pairs at `--tier smoke`, `quick` (default), or `full`.
The full tier has 2,304 distinct retrieval scenarios, each containing question, evidence and order pairs.
The scenarios share templates, so they are not necessarily statistically independent. These are development
diagnostics, not a final test: uncertainty is conditional on the template families, and generated
histories and gold histories measure different conditions. Inspect individual responses as well as
aggregate scores; do not infer general performance from these synthetic cases.

```bash
uv run --no-sync projects/gpt/cli.py diagnostic --ckpt runs/gpt/<run-id>/checkpoints/last.ckpt --mode chat --tier quick
uv run --no-sync projects/gpt/cli.py diagnostic --ckpt runs/gpt/<other-run>/checkpoints/last.ckpt --mode chat --tier quick --reference runs/gpt/<run-id>/diagnostics/<result-dir>
```

`--mode base` uses base-model formatting; use the same mode, tier, seed, batch size, generation
budget and device for a reference comparison. `--device` accepts `auto`, `cpu`, `cuda`, or `mps`;
`--max-new-tokens` defaults to 96. Each invocation writes a new directory under the checkpoint's
run `diagnostics/`, or to a new explicit `--output` directory. It never changes a previous result,
run configuration, or W&B. `scenarios.jsonl`, `rows.jsonl`, `summary.json`, `report.md`, and
`manifest.json` record the cases, responses, summary and SHA-256 provenance, including the diagnostic,
model loading, chat formatting, evaluation and scoring source files. Reference comparisons
require matching scenario, settings and code identities, verify saved artifact hashes and re-hash the
reference checkpoint; retain that checkpoint at its recorded path. A failed write may leave an
incomplete directory without a manifest, which cannot be used as a reference.

`prepare-evals` fetches what the HF cache lacks (WikiText, PG-19, MMLU, and the sets added later: COPA, Winogrande, StoryCloze, CBT and LAMA, which is 116 MB) and, for FineWeb-Edu, saves the
validation documents' URL and edu score to `raw/fineweb-edu/validation/docs.json`. For cache-only scoring, set
`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`. Use `--no-wandb` to skip publishing results.

- `eval runs/gpt/<id> --tasks core --skip-saved` (or `EVAL=core` in a sweep) selects LAMBADA, BLiMP, ARC-Easy, ARC-Challenge, HellaSwag, PIQA, SciQ and WinoGrande. Add `val` after `core` for corpus BPB. This uses the standard benchmark splits, including test data for LAMBADA, ARC and SciQ. Reserve it for selected checkpoints. The historical six-task SWA validation mean used validation splits and omitted LAMBADA and BLiMP; keep it separate.
- `--quick` is a fast check: 500 items per task (LAMBADA's 5,153 passages in full: it is the signal runs are compared by, and costs about a second), 2M tokens of each loss set, and val, wikitext, pg19, blimp, hellaswag, piqa, sciq and lambada (each only where the flag is not given). It is saved apart from a full evaluation and never logged to W&B. `--limit` takes the first N items of a task in file order, not a random sample, so a quick accuracy describes those items: on the 42M models the first 500 hellaswag items score about 0.10 above the full set (acc_norm 0.38 against 0.28). Compare models on the same quick suite, but do not read its accuracies as a task's level; the loss sets, LAMBADA and BLiMP agree with the full run to within noise.
- The task data load once per process and are shared by every checkpoint of a call: the multiple-choice, BLiMP and LAMBADA sets are read straight from the Arrow files of the `datasets` cache (`hf_dataset`: about 1 ms a set instead of 0.4-0.9 s through `load_dataset`, and `datasets` is never imported; a set with no single cached copy, or a `+` split, falls back to `load_dataset`), the window plans are cached per tokenizer, the next checkpoint's hash is computed while the current one is scored, and a background thread builds the encodings and window plans of the later tasks (`prepare_task`, into the same cache, which builds each key once) while the GPU scores the first.
- `--skip-saved` loads the tasks already saved for this checkpoint and these settings instead of scoring them again (a vocabulary sweep's second pass, or a crash half way through the suite, costs a few seconds); it cannot notice a change to the scoring code, so leave it off after one.
- `--harness {ours,official}` picks who scores. `ours` (the default) is the fast path for tracking runs. `official` runs hellaswag, piqa, sciq, lambada, arc_easy, arc_challenge, winogrande and blimp through lm-evaluation-harness, on the same scoring path and model, for the formats and numbers others publish (`uv run --group gpt cli.py eval --harness official <run>`). The loss sets (val, wikitext, pg19) and the synth_* sets have no official version and run ours, marked `"harness": "ours"` in the results. Official results are saved under their own key (the harness release and `--official-bos` are part of it), in `eval_official.json` and `eval_official/...` in W&B, so they never replace ours. It is slower: on the 42M model the quick suite takes 32 s against 11 s (64 s without the next tip), more for BLiMP's 67 subsets.
  - The harness caches the requests it builds (BLiMP's 33.5k take 55 s) in `<data root>/lm_eval_cache/<release>/`; the first checkpoint of a first run pays for it. Once the datasets are cached, `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` skips its Hub check for each of the 67 BLiMP subsets and halves the time.
  - The two suites agree on `acc` to within 0.002 on hellaswag, piqa, sciq and lambada at 500 items, once `--official-bos` is on, and differ by convention elsewhere: the harness does not put the end-of-text token before a context (off by default: `--official-bos` adds it, as our scoring does), it counts an answer's length in characters without its leading space for `acc_norm` (ours: bytes with it), and it scores a BLiMP sentence with a leading space (ours: as a document start, without; on the 42M model 0.775 against 0.7542, with up to 0.35 of difference on single paradigms). Report the official numbers for comparison with other models, ours for comparing our own runs.
- `--bf16-residual` keeps the residual stream in bf16 while scoring, as the sublayers and norms already work in it: about 3% faster on a large model (855k to 881k tok/s at 8 layers x 512) for a shift of about 1e-4 relative in the losses and a near-tie item or two in the accuracies (val 3.7532 to 3.7533, pg19 5.0683 to 5.0686, blimp 0.7542 to 0.7546 on the 42M vocabulary-sweep model). Training keeps the stream in float32, so the default scores the same numerics; the flag is saved under its own key and has no effect with `--exact`.
  evaluation and never logged to W&B; its error bars are about twice as wide.
- `--exact` scores with the classifier in float32, as evaluations did before the fused kernel (about 4x slower on a 32k vocabulary). Off by default: the hidden states and the classifier are rounded to bf16, as
  training's autocast does, and `nll.py` takes the cross-entropy and the top-1 from the classifier's tiles without writing the logits, and runs each RMSNorm as one kernel instead of eight (with the residual add before it), the rotary embedding as one and each SwiGLU's gate and up projections with their product as one. Together they make scoring about twice as fast as the eager network; the norm and the classifier change the losses by 3e-6 relative at most, the rotary kernel is bit-identical to eager and the SwiGLU kernel gives the same values wherever the hidden size is a multiple of 32 and dim >= 64, and Triton compiles the kernels on the first run on a machine (a few seconds, then cached). The mean losses agree with the float32 ones to about 1e-5 relative (a single token's loss moves by about 0.003, with no bias).
  An accuracy moves only through near-tie items, a few of 500 (at most 3% relative, a typical task well under 1%). Compare runs scored the same way. The setting is part of the results key, so the two never mix.
- `--compile` compiles the network for the scoring and pads every pass to one of a few widths (128, 256, 512, 1024, `block_size`) so that it compiles a handful of times; results match the eager ones to float rounding
  (a test checks the padding). Eager attention runs FlexAttention unfused, so this is meant to be faster; it has not been timed yet, so it is off by default.
- `--hf <model id>...` scores Hugging Face causal LMs (e.g. `HuggingFaceTB/SmolLM2-135M openai-community/gpt2`) on the same texts. The token-id sets (`synth_copy`, `synth_loop`) are left out by default and refused by name; the synthetic sets are scored when built. The loss sets are in bits per byte, which does not depend on the tokenizer, and our
  validation shards are decoded back to text (lossless: the bytes match the corpus metadata) and re-tokenized. Results go to `<runs>/gpt/hf/<model>/eval/` and, as a full evaluation, to W&B as one run per model in the
  group `hf-reference` (eval values only).

Each completed task is saved to `<run dir>/eval/<key>.json`, keyed by the checkpoint SHA-256 and evaluation settings (the classifier precision among them: `--exact` keeps the keys of the evaluations from before the fused kernel).
Calls with matching keys can fill in tasks over time. Full evaluations also update `<run dir>/eval.json` with the latest
full report. Quick checks using `--limit` or `--limit-tokens` have their own reports. W&B metrics use
`eval/<task>/<metric>`, one history row at the run's last step so charts have a point (a full evaluation only: a `--limit` check does not overwrite it) and the run ID from the run's W&B directory when available. By default `eval` runs every task.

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
- **Synthetic sets.** `cli.py synth` writes them to `<DATA_ROOT>/gpt/tokens/<tokenizer>-<V>/<source>/synthetic/` (`--out` changes it): 500 items each of kv, copy and repetition, 125 per lambada distance, 20 facts and 32 loop prompts. The sets are shuffled, so `--limit` takes a random sample, and `manifest.json` gives each file's SHA-256 and the counts requested, built and available. An eval reads a set only when its digest still matches the manifest, and records it in the result. Items are built to fit `--block-size` (2048 by default): a model with a shorter window skips the longer ones and reports how many. A kv item's bucket is its nominal distance; its measured filler, which lies 0 to 96 tokens under that, is kept as `distance_tokens`. The lambada trigram model counts the first 20M training tokens (`LM_TOKENS`), and a candidate is kept only when that model gives its target a geometric-mean probability of at most 0.02 (`LOCAL_MAX_P`). The sets are for seeing what a model does with long-range context, not a leaderboard: at 100 items the standard error is about 5 points.
- **Long answers.** An item whose longest answer fills the window cannot be scored by that model, so it is left out and counted in `skipped` (PIQA has recipes of 300 tokens: one of
  the first 500 items against a 256-token window, none at 1,024). A prompt longer than the window loses its start.
- **Checked.** On a finished TinyStories run `loss_2m` equals the logged `val/loss` to 1e-4, and the two scoring paths (windows; padded prompt + answer batches) agree to 2e-6. On a random
  FineWeb-Edu model (4.6M parameters) every loss and slice is `ln(32768)` and every accuracy is at chance, the whole suite runs in under two minutes on a shared GPU, and
  `docs.json` lines up with the shard stream document by document (tokens and bytes per document correlate 0.994; shifted by one document, 0.0). Each task's result is written to `eval.json` as it finishes.

### Resuming a run

`--cooldown N` makes the last N steps of a run decay the LR linearly from the peak to `--min-lr-ratio` x peak (constant before: `--lr-schedule` stays `constant`). With `--resume` it branches a decayed copy
off a constant-LR run: set `--max-flops` so that max steps minus N is the checkpoint's step. The run it came from is untouched, and the copy cannot be extended.

`pretrain --resume <ckpt> --max-flops <TOTAL>` continues a run: weights, EMA, optimizer, step and token count come from the checkpoint, and the data continues on windows it has not seen. The training order is a fixed permutation of the corpus seeded by `--seed` (`data.PermSampler`), and every checkpoint records how many windows were consumed (`data_order`). `--max-flops`/`--tokens-per-param`/`--max-steps` are the run's total, so raise them; the model and optimizer flags must equal the checkpoint's (a mismatch is an error naming the flags), and the LR must be `constant` (a decaying schedule depends on the total length). Because a constant LR with EMA does not depend on the planned length, the first k steps of a long run equal a k-step run, so a resumed run is a longer run. The budget is capped at one pass over the corpus (the printed `WARNING` says so when `--max-flops` or `--tokens-per-param` asks for more): going further would repeat data. A checkpoint made before this flag has no `data_order`: `--resume` refuses it unless `--allow-repeat-data` (a fresh permutation then repeats about `windows seen / corpus` of the data). The resumed run is a new run id and W&B run; its step counter continues from the checkpoint. The mix, tokenizer and vocabulary must equal the checkpoint's (the data order is a plan over the mix's windows, `data.mix_plan`, rebuilt from them); the corpus cannot be extended in place.

## Supervised fine-tuning

**Target: a small reading and rewriting assistant.** The 12-layer base was pretrained only on FineWeb-Edu, with no separate code, math, or chat mix.
Prioritize short answers grounded in supplied passages, explanations or rewrites that preserve source facts, and useful follow-ups when a user
clarifies or corrects something. Judge correctness first, then length and turn endings. JSON is an optional way to deliver an answer, not a
primary capability or a substitute for getting the answer right.

The **reader-v1** mix targets 40k passage examples, 8k short answers, 8k matched swaps, 4k follow-ups and
4k absent answers, with 8k examples reserved for RL and 512 each for dev and test. These are intended counts, not
results. Prepare it once from the repository root, whether launching v1 or building v2:

```bash
uv run projects/gpt/cli.py prepare-sft --mix reader-v1 --max-length 512 --val-examples 512
```

**reader-v2** extends the existing full `data/gpt/sft/reader-v1.json` without changing it: 16k synthetic
corrections, 8k synthetic missing-field questions, 16k SmolTalk rewrites, 16k SmolTalk summaries and 8k
short Smol-SmolTalk instructions. It retains v1's validation, dev, test and RL panels exactly. It requires
the v1 artifact and the pinned Hugging Face datasets in the local cache; the following forbids downloads:

The 8k missing-field questions are paired with the first question of 8k corrections: the question and
two other facts match, while the queried fact is replaced by an unrelated note. Both variants include the
same missing-answer instruction, so it is not itself a negative-case cue. Correction follow-ups retain four
wordings and identify their item, allowing deduplication without collapsing those wordings.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME=/mnt/ai/data/hf uv run projects/gpt/cli.py prepare-sft --mix reader-v2 --max-length 512 --val-examples 512
```

V2 fixes seed 0, base vocabulary 16384, length 512 and validation 512. It keeps whole conversations, system
turns and assistant-only masks, deduplicates individual normalized user turns against v1, the panels and
other additions (even when system messages differ), and screens long held-out passage prefixes. This is not
a semantic leakage guarantee. Rewrites reject common editing commentary and numeric literals not present in
user input, and all external replies are length-limited; responses are never edited. These heuristics do not
guarantee factual fidelity or preservation of every qualifier, nor exclude all commentary or unsupported numbers.
Summaries also reject detected violations of explicit person-pronoun bans and unusually large or consecutive
clusters of content words absent from the user text. Lexical matching can reject valid paraphrases and miss
hallucinations, implicit constraints, and forms of unsupported content.
Inspect samples before use. Source revisions, rejection counts, token counts and the v1 file hash are recorded
in the artifact. Reader-v2 uses the same per-conversation loss and evaluation/GRPO guards as v1; use its own
data file consistently because GRPO checks the SFT dataset hash.

Once the desired dataset is prepared, choose **one** launcher; neither prepares data:

```bash
bash projects/gpt/sweeps/reader.sh            # reader-v1 (default)
# OR
bash projects/gpt/sweeps/reader.sh reader-v2  # reader-v2
```

Prefix the chosen command with `DRY=1` to print its commands without running them.

The optional argument selects the prepared dataset (default `reader-v1`). For `reader-v2`, the launcher also runs
`chat-eval <selected snapshot> --suite grounded` for manual rewrite inspection; it does not suggest the v1 GRPO launcher.

The launcher trains `sft-l12-t30-reader-v1` or `sft-l12-t30-reader-v2` from `b81a9c21/checkpoints/last.ckpt`, batch 16, LR 5e-5, warmup 100,
one epoch, clip 1, cosine decay and no EMA, then runs reader evaluation on the new run's dev split. It fails
if run discovery is ambiguous, and respects `ZOO_DATA_ROOT` and `ZOO_RUNS_ROOT`. The reader-v1 data opts into
per-conversation loss and five live-weight snapshots (10%, 25%, 50%, 75%, 100%). Reader evaluation scores the five,
samples 32 responses from each of the top two, and writes reports with a recommendation; prefer that recommendation
over choosing solely by `val/loss`. `reader-eval` accepts positional checkpoint files or run directories; defaults are
`--split dev` (also `test` or `rl`), `--samples 32`, `--sample-top 2`, `--group-size 8`,
`--max-new-tokens 96`, and `--seed 0`. The dev recommendation writes the absolute snapshot path to
`<sft-run>/reader_eval/selected.txt`. The launcher then screens that snapshot on 200 RL examples with eight
32-token samples each and, for v1, prints the separate GRPO command; it does not start GRPO or evaluate the test split.

Review the reports before deciding whether to run GRPO: look for at least 20% mixed correct/incorrect groups and
credible short-QA accuracy. These are manual screens, not enforced thresholds. For v1 only, after review, run the
printed command, or:

```bash
DRY=1 bash projects/gpt/sweeps/reader_grpo.sh <sft-run>
bash projects/gpt/sweeps/reader_grpo.sh <sft-run>
```

The second launcher reads and validates `selected.txt`, trains `grpo-l12-t30-reader-v1`, and compares the SFT
snapshot with GRPO steps 10, 25 and 50 on the same dev set (`--sample-top 4`). Defaults are 50 updates, eight groups
of eight, 32 generated tokens, temperature 1, up to 80 groups per step, LR 1e-6, KL beta 0.02 and clip epsilon 0.2.
If the 80-group cap is reached without enough mixed groups, the update aborts. There is one on-policy update per batch,
so policy-ratio clipping is inactive (the ratio is 1); gradient norm clipping remains active.
It does not evaluate test. Optionally run historical checks separately, using the selected snapshot file:

```bash
uv run projects/gpt/cli.py chat-eval <selected-snapshot.ckpt> --suite grounded
uv run projects/gpt/cli.py chat-eval <selected-snapshot.ckpt> --suite squad32
```

Inspect responses and grounded rewrite fidelity manually: small screens and exact-match metrics alone do not
establish general ability. Keep the test split held out for final assessment, not snapshot selection.

`prepare-sft` shuffles the pinned [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) train and test splits with a fixed seed.
It keeps 20,000 train and 500 validation conversations that fit in 1,024 tokens at vocabulary 16,384, with repeated first user prompts excluded across both splits.
The encoded file is `data/gpt/sft/smol-smoltalk.json`; both runs use that file and the same shuffle seed. Preparation can write an alternate file with `--out`, selected during training with `--data`.

`prepare-sft --mix short-instructions` builds a separate `data/gpt/sft/short-instructions.json`: 30,000 SmolTalk examples
(equal parts Magpie, constraints, and rewrite), 10,000 SQuAD 1.1, 3,000 Dolly closed QA/extraction/classification, and
1,500 Everyday Conversations. It holds out 500 validation examples, filters per-source reply lengths, deduplicates by
the sequence of user turns, and records the actual prompt-plus-reply and assistant-only token counts by source. Select
it with `sft --data data/gpt/sft/short-instructions.json`.

`prepare-sft --mix grounded-instructions` builds `data/gpt/sft/grounded-instructions.json` for this target: more SQuAD, SmolTalk
rewrite and summarization, plus constraints, some Magpie, Dolly, and Everyday Conversations. A small, disjoint SQuAD slice asks for
simple JSON directly or in a follow-up; it uses the same reference spans as the plain-text task. Start from the same pretrained
checkpoint when comparing with the short-instructions run.

SFT loads the base checkpoint's EMA weights and starts a fresh optimizer in bf16. The default run is one epoch at peak LR `1e-4`.
Loss is on assistant content and `<|im_end|>` only. Legacy SFT `val/loss` is assistant-token-weighted; reader-v1 uses an equal-weight per-conversation mean, so the two are not directly comparable.
`cli.py chat --ckpt runs/gpt/<sft-run-id>` opens an interactive chat using the same template and keeps recent turns in context.
Type `:reset` to clear history or `:quit` to exit. Use `--temperature 0 --repetition-penalty 1` for the same greedy decoding as `chat-eval`.
`chat-eval` takes either run directories or checkpoint files, including base checkpoints. It runs 120 fixed, checkable cases across JSON, extraction, short-passage QA, formatting, and multi-turn corrections.
It saves each generated answer and the scores in `chat_eval.json` (or `chat_eval-<checkpoint stem>.json`) and logs `chat_eval/*` for `last.ckpt` to W&B, unless `--no-wandb` is set.
Use the same generation budget for comparisons. This suite measures specific instruction-following behaviors; writing quality still needs human review.
`chat-eval --suite grounded` adds a separate, fixed panel of grounded QA, follow-ups, JSON as a requested output format, and six rewrites.
It saves `grounded_chat_eval.json`; the exact accuracy excludes the rewrites, whose responses and fidelity rubrics are included for manual review.

## W&B workspaces

`uv run --group gpt projects/gpt/cli.py workspace` builds the project's saved views on W&B. `tools/workspace.py` is their source: change it and run the command again, which rebuilds each view in place at its URL
(the URLs are kept in `<runs>/gpt/workspaces.json`; `--new` makes fresh views, `--views evals lr` picks some, `--dry-run` prints them without touching W&B). A hand edit in the UI is overwritten by the next run.
The pretraining views show only the 2,048-token-block runs, so the older 256-token study stays out of the way.

- **Training**: every run's train and val loss and bits per byte against steps and against FLOPs, the learning rate, gradient norm, update ratio, weight norm and steps per second.
- **Evals**: the full evaluation suite of the 20-tokens-per-parameter models (the constant-LR trunks are left out): nine scores against parameters, val bits per byte against FLOPs, bars per model, bits per byte by position in the window, and a parallel-coordinates overview.
- **LR sweep**: group `lr` at 20 tokens per parameter: final loss, bits per byte and BLiMP against the peak LR, coloured by layers (the fp8 and seed repeats sit on their bf16 twin's x, so they show the noise).
- **Token budget**: groups `tpp` and `lr` at the working LR (x0.7) and 5, 10, 20 or 40 tokens per parameter: final loss and bits per byte against the budget, and loss against FLOPs.
- **MoE vs dense**: the annealed runs of group `moe` (the cooldown branches; the trunks are left out) against the dense 20-tokens-per-parameter runs of groups `tpp` and `lr`: final loss against active and total parameters, the cooldown curves, the sweeps (LR, experts, balance-loss weight), router balance, steps per second and the evals (a MoE run shows them once its full `cli.py eval` has run).
- **SFT**: assistant train and validation loss, reader content and turn-ending validation losses, gradient clipping fraction and fixed instruction eval scores for group `sft`. Legacy loss is token-weighted; reader-v1 loss is per conversation.
- **GRPO**: group `grpo` learning loss, KL, mixed-group rate, search and learning group counts and timing. `train/reward` covers accepted mixed groups only; `train/reward_all` covers all sampled groups. One on-policy update per batch leaves policy-ratio clipping inactive, while gradient norm clipping remains active; the default 80-group cap aborts an update if search finds too few mixed groups.

**Keep the views up to date.** They read names and values that this project changes, so a change to any of these also edits `tools/workspace.py` (in the same commit) and is followed by `cli.py workspace`:
a metric name that is logged (`train/…`, `val/…`, `perf/…`, `stats/…`, `eval/…`) or an evaluation task; a sweep's group or name scheme; a new stage (sft, dpo, grpo) or sweep, which gets its own view; and the values the filters
hard-code: the 2,048 block, the 20 tokens per parameter of the Evals and LR views, the working LR band of the Token budget view (x0.7, 0.00135 to 0.00145; the L=10 and L=12 runs at x0.65 sit outside it), the MoE view's `tokens_per_param` 0 (MoE runs are launched with `--max-steps`, so their config has no budget) and 20, its `cooldown >= 1` (the branches, not the trunks) and the group names.
New runs of the same kind appear by themselves: a filter selects runs, so nothing is edited for them.

The evaluation numbers are in each run's summary as `eval/<task>/<metric>` (a full `eval` writes them; `--quick` never does), so the panels read them as summary metrics. In a W&B query panel, `runs.summary["eval/val/bpb"]` is one number per run.

## Data pipeline

Three stages, each cached under `<DATA_ROOT>/gpt/` (`data/` and `runs/` are symlinks to `/mnt/ai/zoo/...`, see `CLAUDE.md`), so a new vocabulary never downloads again and a data mix never encodes again:

```
raw/<source>/{train,validation}/shard_NNNN.txt + meta.json      download   (once per source)
tokenizers/<name>/tokenizer-<V>.json + meta.json                tokenizer  (once per set)
tokens/<name>-<V>/<source>/{tokenizer.json,train,validation}    encode     (per size and source)
```

| Source | Hub dataset | Notes |
| --- | --- | --- |
| `fineweb-edu` | `HuggingFaceFW/fineweb-edu` sample-10BT | 5,000 validation documents |
| `fineweb-edu-5b` | the same stream | stored apart, for a long download: the same 5,000 validation documents and the same first training documents as `fineweb-edu`, so `val/fineweb-edu` scores it too. `download --source fineweb-edu-5b --tokens 5750000000` reads about 21 GB of text, 5.1B tokens at vocabulary 16,384 (the stream gives 0.89 tokens at 16,384 for each at 4,096), and `encode --sources fineweb-edu-5b --vocab 16384` writes them (10 GB) |
| `wiki` | `wikimedia/wikipedia` 20231101.en | seeded shuffle, articles under 1,000 characters skipped, WikiText-103's validation and test articles left out (title and 13-gram overlap) |
| `code` | `codeparrot/codeparrot-clean` | Python files from GitHub |
| `math` | `HuggingFaceTB/finemath` finemath-4plus | |
| `books` | `emozilla/pg19` train | Project Gutenberg; PG-19's own test split is the `pg19` eval, so none of it is trained on; 50 validation books |
| `chat` | `HuggingFaceTB/smoltalk` all | conversations in the `<|im_start|>role ... <|im_end|>` template, which is the only source with those markers in its text |

- **One text for every vocabulary.** `download` reads enough text for 500M tokens at vocabulary 4,096, the most tokens per byte, and the validation documents are fixed. A larger vocabulary encodes the same bytes into fewer tokens (see `tokenizers/<name>/meta.json`), so a vocabulary sweep trains on the same text, not the same token count.
- **Nested tokenizers.** One BPE of 32,768 tokens is trained on a byte-balanced sample of all the sources, and the smaller sizes are its prefixes: merge k makes token 259 + k, so the first V - 259 merges are the V-token tokenizer (a test checks that this equals training at that size). The tokenizer is trained on every source so that a mix experiment never changes it.
- **A mix is a flag.** `--mix fineweb-edu=0.7,wiki=0.3` draws windows by weight from the encoded sources (`data.mix_plan`: a seeded random subset of each source's windows, so the epoch is `min(windows / weight)` windows and none repeats).

### Comparing vocabularies and mixes

- **Never compare a per-token loss across vocabularies.** Compare `val/bpb` (bits per UTF-8 byte of the same validation documents) and the evaluation suite (`eval`, which is in bits per byte or accuracy).
- **Vocabulary sweep.** The model body (layers, width: the non-embedding parameters) and the text are the same across sizes; the embedding grows with the vocabulary (it is `V x dim`, a large share of a small model), and the training FLOPs per token include the `2 x V x dim` output projection (`Config.train_flops_per_token`). Compare at equal FLOPs, `--max-flops`, on `val/bpb`, and look at the per-source `val/bpb/<source>`; sweep several model sizes, since the best vocabulary grows with the model.
- **Mix sweep.** Fix the tokenizer and size (the winner of the sweep), and the compute (`--max-flops`). Name the same `--val-sources` in every run, so that all mixes are scored on the same texts. A mix is better by `val/bpb_mean` (the plain mean over the sources) and the evaluation suite, not by `val/bpb`, which is weighted by the mix and rewards a mix for fitting its own validation set.

## Reference models

The base model is 14 x 832 (Muon 0.46e-3), trained from its 10 tokens per parameter run to 40 (4.84B tokens, `final`), and a decayed copy of it with 0.5B more tokens (`decay`). Bits per byte for the loss sets (lower is better), accuracy for the rest:

| | val | wikitext | pg19 | blimp | arc_easy | arc_challenge | mmlu | hellaswag | piqa | sciq | lambada |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 x 832, decayed, 5.32B tokens | 0.960 | 1.051 | 1.340 | 0.799 | 0.456 | 0.249 | 0.272 | 0.338 | 0.615 | 0.809 | 0.313 |
| 14 x 832, constant LR, 4.84B tokens | 0.987 | 1.079 | 1.370 | 0.796 | 0.436 | 0.233 | 0.255 | 0.320 | 0.615 | 0.794 | 0.296 |
| GPT-2 (124M) | 1.027 | 1.026 | 1.435 | 0.825 | 0.405 | 0.221 | 0.256 | 0.314 | 0.632 | 0.775 | 0.336 |
| SmolLM-135M | 0.871 | 0.933 | 1.194 | 0.799 | 0.556 | 0.287 | 0.286 | 0.432 | 0.684 | 0.855 | 0.385 |
| SmolLM2-135M | 0.870 | 0.894 | 1.093 | 0.805 | 0.584 | 0.291 | 0.296 | 0.437 | 0.680 | 0.849 | 0.436 |

(ARC, MMLU and HellaSwag are `acc_norm`; PIQA, SciQ, LAMBADA and BLiMP are `acc`.)
