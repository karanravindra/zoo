# GPT overnight study — 19 December 2026

Retrospective written 21 December from saved local artifacts; oversight was delayed. All times below are UTC. No new training, evaluation, downloads, GPU work, remote writes, test-set access, or commits were performed for this report.

## Decision

The matched single-seed experiment does **not** establish an overall reader-dev winner. Register versus control is +1.95 percentage points, 95% paired cluster interval −3.01 to +6.92; gated versus control is −2.54 points, interval −7.49 to +2.41. Both include zero. Register improves the observed followup slice but loses on short examples; gated loses substantially on absent examples. These are exploratory, correlated slices, not independent confirmations. Natural passage success remains only about 29–31%.

The register model deserves a longer matched training test as a hypothesis, not a conclusion: its four slots every 128 positions may need more tokens to learn useful routing. Its slower profile and weaker update diagnostic are real counterweights. Sliding-window attention was **profiled, not trained**; the local timing result is not evidence of quality.

## What ran and when

The initial `--run` launch failed at argument parsing (`queue-launch.log`: unrecognized `--run`); the saved script now accepts that option, so the error reflects the launch-time version, not proof that the current file was used unchanged. The successful control pretrain began at 14:00:21, not at the 06:49 study-directory timestamp. Control took 3,771 s, gated 3,900 s, and register 4,190 s; each completed. The recovery queue began with control diagnostics at 15:03:12. SFT began 17:24:54; all three SFTs and reader-dev evaluations succeeded. The register chat diagnostic failed at 17:35:40 after 75 s; control and gated chat diagnostics succeeded. Historical diagnostics ended 17:57:56, when the runner recorded `plan complete`, before its 20:18 reporting cutoff and 20:49 hard cutoff. Saved timestamps do not establish when the failed initial invocation occurred.

| Arm | Pretrain run | Reader-SFT run, step 4000 | Pretrain val BPB, lower better | Pretrain time |
|---|---|---|---:|---:|
| Control | [d9675c53](https://wandb.ai/karanravindra/gpt/runs/d9675c53) | [9cae2951](https://wandb.ai/karanravindra/gpt/runs/9cae2951) | 1.11156 | 62.9 min |
| Attention gate | [66327c92](https://wandb.ai/karanravindra/gpt/runs/66327c92) | [1cdf084c](https://wandb.ai/karanravindra/gpt/runs/1cdf084c) | 1.10531 | 65.0 min |
| Registers | [691e79e0](https://wandb.ai/karanravindra/gpt/runs/691e79e0) | [649e138d](https://wandb.ai/karanravindra/gpt/runs/649e138d) | 1.11320 | 69.8 min |

Links are constructed from saved entity/project/run IDs, not checked remotely. Common pretraining: seed 0, L8, aspect 64, FF multiplier 4, 2,048 context, global and micro batch 16,384 tokens, 51,250 steps (~839.7M nominal tokens), 10,250-step cooldown, constant schedule with peak LR 0.0014 and width exponent 1, EMA 0.999, document mask, base 16K tokenizer, tensorwise FP8, FineWeb-Edu-5B only. Gate adds `--attn-gate`; register adds four registers every 128. SFT uses the corresponding last base checkpoint, frozen reader-v1, cosine schedule and EMA 0; inspect each run's `config.json` for complete settings and defaults. Evaluation uses greedy dev, 96 maximum new tokens, no sampling; 4,000-step snapshots, not necessarily the last SFT checkpoints.

## Reader dev: matched cases

| Greedy passed | Control | Register | Gate |
|---|---:|---:|---:|
| Overall, 512 | 283 (55.27%) | 293 (57.23%) | 270 (52.73%) |
| Natural passage, 103 | 30 (29.13%) | 32 (31.07%) | 30 (29.13%) |
| Short, 103 | 45 (43.69%) | 32 (31.07%) | 44 (42.72%) |
| Swap, 102 | 82 (80.39%) | 77 (75.49%) | 82 (80.39%) |
| Absent, 102 | 70 (68.63%) | 74 (72.55%) | 40 (39.22%) |
| Followup, 102 | 56 (54.90%) | 78 (76.47%) | 74 (72.55%) |

These are stored `greedy[0].passed`, not sampled pass@k. All 512 IDs matched across the three files; task, pair ID, messages and reference answers also matched. For each comparison, calculate the difference of passed indicators on each matched ID, second arm minus control. Cluster by `pair_id` where present, otherwise by case ID: 461 clusters (51 two-case pairs and 410 singletons). The equal-case-weighted difference has cluster-robust SE `sqrt(G/(G−1) * sum_g (sum_i d_i − n_g * mean(d))²) / N`; intervals use ±1.96 SE. This respects known swap pairs, but not unrecorded common source documents, templates or other dependence. These normal-approximation intervals describe case sampling conditional on one trained model per arm; they do not measure training-seed variation, multiple-comparison effects, or generalization to new task families. No inference is made from overlapping marginal intervals.

**Followup distinction matters.** Of the 102 followups, the supplied previous assistant message exactly matches an accepted answer in 34 cases (case-insensitive, whitespace-trimmed): control / register / gate passed **13 / 32 / 30**. On the other 68, where the answer changed, they passed **43 / 46 / 44**, and generated an exact stale repeat of the previous assistant message **11 / 17 / 12** times. Thus 19 of register's 22 net additional followup successes come from the repetition subset; the changed-answer subset contributes only 3, while register also has more stale repeats. This is a post-hoc descriptive breakdown, not evidence that the register has learned better updating. Natural short plus passage totals are **75 / 206, 64 / 206, 74 / 206**, respectively.

Actual saved greedy examples, not cherry-picked claims of general capability:

* `passage:5725bae289a1e219009abd92`, question how many ctenophore species are not fully described: accepted “possibly another 25” or “25”; control generated **“25”**, register and gate generated **“100–150”**.
* `dev:absent:45`, missing destination for Vera: reference **“Not stated”**; control and gate generated **“Vera”**, register **“Not stated”**.
* `dev:swap:38:1`, assistant for Uma: reference **“Zoe”**; all three generated **“Zoe”**.

The complete inputs and outputs are in `runs/gpt/{9cae2951,649e138d,1cdf084c}/reader_eval/` under their timestamped directories. These are dev results; no test score is claimed.

## Diagnostics and historical context

Quick base diagnostics report 4,864 fresh cases. Fresh accuracy for control / gate / register was 55.35 / 55.63 / 53.50%; question-pair both-correct was 7.42 / 8.79 / 8.89% (1,024 pairs), evidence-pair 6.72 / 7.66 / 8.91% (1,280), update-pair 39.45 / 36.33 / 24.22% (256), and world-pair 2.73 / 4.30 / 4.69% (256). Both-correct means *both answers correct*, not mere agreement. Runner selection prioritized question-pair both-correct, then natural BPB; it nevertheless selected all three candidates. These small differences and slices are descriptive, not proof of architectural superiority.

Historical base diagnostics on the same quick panel: `0a10c4a0`, `b81a9c21`, `b2049607` fresh accuracy 55.16%, 55.78%, 54.69%; question-pair both-correct 6.35%, 6.54%, 10.06%. Historical chat `c17df14b` step 4000 and `24846f95` step 6000: fresh 46.77%, 46.63%; question-pair 15.43%, 9.08%. Overnight SFT control/gate chat fresh was 38.30%/38.20%, question-pair 8.11%/7.23%. Historical models have different training histories and checkpoint steps, so these are context, not matched causal training comparisons. Base diagnostics rank candidates whereas chat diagnostics generate answers; their accuracy numbers are not interchangeable.

The supplied W&B ID for new historical aggregates is [overnight20261219history](https://wandb.ai/karanravindra/gpt/runs/overnight20261219history). Its remote contents were not accessed or verified for this report; the historical figures above come from the saved local diagnostic summaries.

The register chat diagnostic did not finish: its log records a reserved-marker error. Do **not** treat its incomplete output as a zero score or compare it to completed chat summaries. Repair marker handling and rerun a matched diagnostic only with authorization. Examples and per-scenario detail are in `runs/gpt-overnight/20261219T0649/diagnostics/`; generated-history followups use the model's actual first answer, so repeating an answer is not automatically wrong.

## Synthetic GPU-resident profiles

The saved 12-layer profiles use 2,048 context, 16,384 tokens/step, 10 warmup steps and five windows of 10 steps; they do not match the L8 training arms exactly. Median step times: baseline 145.05 ms; local 142.83 (−1.53%); MLA 141.86 (−2.20%); gate 152.41 (+5.08%); registers 156.26 (+7.73%); QK norm 152.21 (+4.94%); ngram 146.23 (+0.82%); smear 145.69 (+0.45%); value residual 147.77 (+1.88%); fast document mask 147.82 (+1.91%); fast EMA 145.13 (+0.06%); fast norm 159.09 (+9.68%); combined fast options 160.79 (+10.85%). Baseline peak allocated/reserved was 2.394/7.342 GiB; register 2.394/7.578 GiB. See `analysis-latest.md` and `kernels/*.json` for every config and timing window.

Profiles include forward/loss, backward, clipping, optimizer, scheduler and optional EMA, but exclude data loading, Lightning, validation, logging and checkpointing. Compile wrapper and counters are instrumentation, not proof of CUDA graph replay; windows are not independent experimental replicates. The local profile was window 512 with global layers 4, 8, 12. **Proposed next**: matched L8 control versus 512-token local attention with global layers **4 and 8**, same seed, corpus, budget and SFT/evaluation, plus independent seeds and longer-context tests. Report end-to-end throughput and quality, not the L12 microprofile as a realized training gain.

## Data plan versus actual inventory

`/tmp/opencode/gpt-data-plan.md` proposes a 50B-token natural baseline: 25B FineWeb-Edu, 7.5B books/longform, 5B reference, 7.5B docs/QA and 5B code; after a 40B trunk, compare equal 10B continuations with 1B verified diverse synthetic tokens replacing natural data in one arm. This is a proposal, **not an implemented or capacity-verified corpus**.

The dated `data-audit/inventory.json` instead records the existing FineWeb-Edu `sample-10BT` preparations: small training encoding 446,758,845 tokens, larger `fineweb-edu-5b` 5,129,883,945 tokens including EOT, with 4,517,391 raw training documents for the latter. These are stored-token counts, not validated unique loss-bearing capacity for the proposed mixture. Their first seven raw train shards have matching SHA-256s and the validation shard hash matches; the first encoded shard also matches. Do not add the two preparations as independent supplies. The 5B preparation is far short of the plan's 25B FineWeb target and the inventory does not establish the other proposed category quotas, licensing, deduplication, decontamination, or no-repeat capacity. The plan calls for pinned sample-100BT, post-filter tokenizer-specific counts, provenance-aware holdouts, cross-source deduplication, licenses and explicit changed-mixture continuation semantics before the large run. Source scarcity, sampler memory and resume identity checks remain gates. The planned 50B uint16 IDs alone are ~100 GB decimal, excluding raw data, indexes, caches and checkpoints.

## Provenance and limitations

Study root: `runs/gpt-overnight/20261219T0649/`; runner `/tmp/opencode/overnight_gpt.py`; `state.json`, `ledger.jsonl`, logs, profiles, diagnostics, and full file hashes are saved there. Recorded git HEAD is `accbf28835859454c49075fd24c637316c20c9b4`; this is not proof of a clean tree. Recorded reader-v1 SHA-256 is `6e6360c8330c4f8713c15e282c314dfb2a874322feb400bb198605541385e749`, repeated in all reader-dev metadata. Inventory tokenizer SHA-256: `3a8f9bcf6355ec92c7250ac5861a58506feb4a7e0d1425887709a4d2e031faed`; plan hash: `8ff159d96f7ea374e93174009c3555dea7fb857fc8b6cbd2e53afe3bd40bc350`; recorded model source hash: `baddd70607c3229b4fb26334b19217f5c8a10e81ab3905210191a349387cd85c`. Full recorded source, lockfile, corpus metadata and shard hashes are in `source-hashes.json` and `data-audit/inventory.json`; these are historical snapshots, not freshly verified identities of every file at training time.

Next priorities: fix the reserved-marker failure; rerun comparable dev diagnostics; replicate with multiple training seeds and held-out natural/template families; test longer matched register training and the L8 local/global proposal; and implement the data-plan capacity, provenance and continuation gates before scaling. Avoid selecting on dev repeatedly without a separately protected final evaluation.
