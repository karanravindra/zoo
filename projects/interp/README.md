# interp

Sparse-dictionary interpretability on our own models. Today: a **cross-layer transcoder (CLT)** on a `projects/gpt` model.
Next: SAEs and per-layer transcoders on LFM3, then attribution graphs. The port starts from `lfm_sae`, an older project that is no
longer in the tree but is kept at git tag `archive-2026-12-24` (`git show archive-2026-12-24:projects/archive/lfm_sae/README.md`).

A CLT replaces every MLP with sparse features: a feature at layer l reads the MLP input (normed residual) and writes to the MLP
outputs of layers l..L-1. A concept that persists across layers is one feature, which is what attribution graphs need.

| | |
| --- | --- |
| W&B project | `interp`, group `clt` |
| Local run files | `<RUNS_ROOT>/interp/<run id>/` |
| Model | a dense, full-attention `projects/gpt` checkpoint (`doc_mask` and an untied output matrix are supported); `gptnet.py` builds it from the same `zoo.nn` layers, checked equal to `gpt/model.py`, and refuses a checkpoint that uses any other architecture option |
| Data | the model's own corpus shards (`<DATA_ROOT>/gpt/tokens/<tokenizer>-<vocab>/<first source of its mix>/`), random windows, activations computed on the fly |

```
uv run projects/interp/cli.py check --ckpt runs/gpt/<run id>/checkpoints/last.ckpt   # no training: GPT loss + one CLT step on CPU
uv run projects/interp/cli.py clt   --ckpt runs/gpt/<run id>/checkpoints/last.ckpt   # train; --n-latents, --k, --max-steps, --lr
uv run projects/interp/cli.py features --ckpt runs/interp/<run id>/checkpoints/<best>.ckpt   # what each feature responds to
```

CLT size grows with the number of layer pairs: parameters = (L(L+1)/2 + L) x features x dim.

`features` scans held-out windows with a trained CLT and writes `features.json` and `summary.txt` to `<run dir>/features/` (or `--out`).

Validation metrics: `val/fvu` (per layer `val/fvu_L<i>`), `val/dead_frac`, and the replacement model: `val/ce_clean` (the GPT),
`val/ce_clt` (every MLP replaced by the CLT), `val/ce_mean` (every MLP replaced by its mean), `val/loss_recovered`, `val/kl` (KL from the real model's next-token distribution to the replacement's, nats per token) and `val/top1_agree` (how often both predict the same next token).

## Kernels

The CLT's two sparse steps have Triton kernels (CUDA only; CPU and no-Triton fall back to plain PyTorch with the same results):

- `sparse_decode.py`: `sparse_decode(vals, idx, W)`, the top-k gather-sum over decoder rows, forward and backward (replaces `embedding_bag`). `CLT.sparse_sum` uses it.
- `sparse_encode.py`: `topk_encode(h, W, b, k, dead, k_aux)`, bias + ReLU + top-k (and the AuxK top-k over dead features) in one kernel, with a sparse backward for `W_enc` / `b_enc`. `CLT.forward` uses it.

Both are deterministic and checked against the dense reference in `tests/`: `./test.sh interp` from the repo root (the CUDA tests skip without a GPU).

The frozen GPT runs under bf16 autocast on CUDA (`--lm-bf16`, default on); the CLT keeps the trainer's `precision`.
