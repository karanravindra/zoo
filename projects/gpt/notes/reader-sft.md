# Reader SFT (2026-12-19)

L=12, T=30 FineWeb-Edu base (126M params, `b81a9c21`); one epoch, assistant-only per-conversation loss. Both versions use the same natural QA training examples. V1 (`c17df14b`) has 64k examples; v2 (`24846f95`) has 128k, adding 16k corrections, 8k absent, 16k SmolTalk rewrites, 16k summaries and 8k Smol-SmolTalk instructions. V1 has 303k answer-content tokens; the final v2 file has 3.27M, but the v2 training total is unverified.

W&B and all five v2 checkpoints record reader-v2 build SHA-256 `b7fe3913…`. The data file was replaced during training; dev evaluation used the final `a7645052…` build. Held-out panels were preserved.

## Result

Matched 512-item dev set; test untouched. Percentages except corrections:

| version | step | overall greedy | natural greedy (206) | natural pass@32 | absent (102) | actual corrections (34) |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 2,000 | 72.3 | 49.0 | 69.9 | 91.2 | 19/34 |
| v1 | 4,000 | 71.5 | 56.3 | 77.2 | 77.5 | 16/34 |
| v2 | 6,000 | 72.9 | 54.4 | 72.3 | 73.5 | 23/34 |
| v2 | 8,000 | 70.3 | 55.8 | 68.0 | 56.9 | 22/34 |

## Takeaway

V2's best overall is only 3/512 ahead of v1's best. Corrections improve against v1 at 4,000, but the slice is small. At v2 6,000 all 11 correction errors copied the original context. All six grounded rewrites ended, but none fully met their rubrics on manual review: the museum rewrite, for example, omitted an unchanged closing. Mixture and scale changed together, so the effect cannot be attributed to either.

Next compare L10/L12 T20 with matched SFT before longer pretraining; defer GRPO.
