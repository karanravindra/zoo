# interp

Sparse-dictionary interpretability on our own models. Today: a **cross-layer transcoder (CLT)** on a `projects/gpt` model.
Next: SAEs and per-layer transcoders on LFM3 (port of `projects/archive/lfm_sae`), then attribution graphs.

A CLT replaces every MLP with sparse features: a feature at layer l reads the MLP input (normed residual) and writes to the MLP
outputs of layers l..L-1. A concept that persists across layers is one feature, which is what attribution graphs need.

| | |
| --- | --- |
| W&B project | `interp`, group `clt` |
| Local run files | `<RUNS_ROOT>/interp/<run id>/` |
| Model | a dense, full-attention `projects/gpt` checkpoint (no MoE, `global_layers`; `doc_mask` is supported); `gptnet.py` is a frozen copy that loads it (checked equal to `gpt/model.py`) |
| Data | the model's own corpus shards (`<DATA_ROOT>/gpt/tokens/<tokenizer>-<vocab>/<first source of its mix>/`), random windows, activations computed on the fly |

```
uv run projects/interp/cli.py check --ckpt runs/gpt/<run id>/checkpoints/last.ckpt   # no training: GPT loss + one CLT step on CPU
uv run projects/interp/cli.py clt   --ckpt runs/gpt/<run id>/checkpoints/last.ckpt   # train; --n-latents, --k, --max-steps, --lr
```

CLT size grows with the number of layer pairs: parameters = (L(L+1)/2 + L) x features x dim.

Validation metrics: `val/fvu` (per layer `val/fvu_L<i>`), `val/dead_frac`, and the replacement model: `val/ce_clean` (the GPT),
`val/ce_clt` (every MLP replaced by the CLT), `val/ce_mean` (every MLP replaced by its mean), `val/loss_recovered`, `val/kl` (KL from the real model's next-token distribution to the replacement's, nats per token) and `val/top1_agree` (how often both predict the same next token).
