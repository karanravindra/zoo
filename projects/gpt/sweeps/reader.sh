#!/usr/bin/env bash
# Run from the repository root. Prepare the selected reader dataset first.
set -euo pipefail
if (( $# > 1 )) || [[ ${1-reader-v1} != reader-v1 && ${1-reader-v1} != reader-v2 ]]; then
    echo "Usage: bash projects/gpt/sweeps/reader.sh [reader-v1|reader-v2]" >&2
    exit 2
fi
version=${1-reader-v1}
. "$(dirname "$0")/reader_common.sh"
DATA=${ZOO_DATA_ROOT:-data}/gpt/sft/$version.json
NAME=sft-l12-t30-$version
train=(uv run projects/gpt/cli.py reader-sft --data "$DATA"
    --base-ckpt "$RUNS/b81a9c21/checkpoints/last.ckpt"
    --name "$NAME" --ema 0 --lr-schedule cosine)

if [[ -n ${DRY:-} ]]; then
    printf '%q ' "${train[@]}"
    printf '\n'
    printf 'uv run projects/gpt/cli.py reader-eval <new run directory> --data %q\n' "$DATA"
    printf 'uv run projects/gpt/cli.py reader-eval <selected snapshot> --data %q --split rl --limit 200 --samples 8 --max-new-tokens 32\n' "$DATA"
    if [[ $version == reader-v2 ]]; then
        printf 'uv run projects/gpt/cli.py chat-eval <selected snapshot> --suite grounded\n'
    else
        printf 'After reviewing the screen, start GRPO manually with: bash projects/gpt/sweeps/reader_grpo.sh <new run directory>\n'
    fi
    exit 0
fi

snapshot_runs
"${train[@]}"
find_new_run "$NAME"
uv run projects/gpt/cli.py reader-eval "$READER_RUN" --data "$DATA"
read_selected "$READER_RUN"
uv run projects/gpt/cli.py reader-eval "$selected" --data "$DATA" --split rl --limit 200 --samples 8 --max-new-tokens 32
if [[ $version == reader-v2 ]]; then
    uv run projects/gpt/cli.py chat-eval "$selected" --suite grounded
else
    printf 'After reviewing the screen, start GRPO manually with: bash projects/gpt/sweeps/reader_grpo.sh %q\n' "$READER_RUN"
fi
