# zoo

Personal ML experiments: quick ideas in `play/`, longer projects in `projects/`, shared code in `src/zoo/`.

## Where does it go?

| You have | Put it in |
| --- | --- |
| A question or an idea to poke at | [`play/`](play/): one plain-PyTorch file, results in a CSV, no tests, W&B or README. It starts with the question and ends with the answer ([rules](play/CLAUDE.md)) |
| Real training runs that need comparing, or an app | [`projects/`](projects/): rewrite it here with a README, on Lightning and W&B if it trains (benchmarks and other non-training work log to CSV); the play file stays ([rules](projects/CLAUDE.md)). Aim for two active at most |
| Code a second project needs, or a generic layer or kernel | [`src/zoo/`](src/zoo/): layers in `zoo.nn`, kernels in `zoo.kernels` |
| A question asked, and its answer | [`LOG.md`](LOG.md): one row each, with a link |

A new idea starts in `play/`. To begin one, copy the small GPT in [`play/gpt.py`](play/gpt.py):

```
cp play/gpt.py play/my_idea.py
uv run play/my_idea.py
```

## Projects

Status as of 2026-12-24.

| Project | What it is | Status | Start with |
| --- | --- | --- | --- |
| [gpt](projects/gpt/README.md) | Small language model: pretraining, SFT, reader GRPO, evals | active | `uv run projects/gpt/cli.py describe` |
| [dit](projects/dit/README.md) | Latent diffusion transformer and our own image tokenizer, on animals and faces | active | `uv run --group dit projects/dit/cli.py train --help` |
| [tagger](projects/tagger/README.md) | Website to embed, explore, tag and probe a dataset ([not built yet](projects/tagger/README.md#not-built-yet)) | paused | `uv run --group tagger projects/tagger/cli.py serve --help` |
| [interp](projects/interp/README.md) | Cross-layer transcoder on a `gpt` model | paused | `uv run projects/interp/cli.py check --help` |
| [fastdocling](projects/fastdocling/README.md) | Drafter models for speculative decoding of granite-docling | paused | `uv run projects/fastdocling/cli.py train --help` |
| [digitnet](projects/digitnet/README.md) | CNN digit classifier; the single-stage reference | done | `uv run projects/digitnet/cli.py train --help` |
| [digitdreamer](projects/digitdreamer/README.md) | Autoencoder and rectified flow that draw digits; the multi-stage reference | done | `uv run projects/digitdreamer/cli.py ae --help` |

The old pre-Lightning projects (celeba_gen, latent_analysis, ledger, lfm_sae, pixel_art, pretrain, runs_viewer, tinystories) were deleted and live on at the git tag `archive-2026-12-24`.

## Setup

```
uv sync --all-groups   # every project's dependencies, and pytest
./test.sh              # every project's tests; ./test.sh gpt runs one
```

Some commands need a dependency group, as `uv run --group <name> ...`:

- `dit`: the dit project.
- `tagger`: the website, its tests and the BioCLIP 2 embedder.
- `gpt`: only `workspace`, `eval --harness official` and `--fp8` training.

Large data and runs live on the Linux box, in `/mnt/ai/zoo/data` and `/mnt/ai/zoo/runs`, reached through the `data` and `runs` symlinks. A Mac checkout doesn't have them: paths default to plain `data/` and `runs/` folders in the repo unless `ZOO_DATA_ROOT` and `ZOO_RUNS_ROOT` point elsewhere.

Rules for the whole repo are in [`CLAUDE.md`](CLAUDE.md).
