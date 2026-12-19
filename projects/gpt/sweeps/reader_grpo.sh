#!/usr/bin/env bash
# Run from the repository root, after reviewing the SFT screening results.
set -euo pipefail
. "$(dirname "$0")/reader_common.sh"

if (( $# != 1 )); then
    echo "Usage: bash projects/gpt/sweeps/reader_grpo.sh <SFT run directory>" >&2
    exit 1
fi
sft=$1
NAME=grpo-l12-t30-reader-v1
if [[ -n ${DRY:-} ]]; then
    printf 'Read selected checkpoint from %q/reader_eval/selected.txt\n' "$sft"
    printf 'uv run projects/gpt/cli.py grpo --sft-ckpt <selected snapshot> --data %q --name %s\n' "$DATA" "$NAME"
    printf 'uv run projects/gpt/cli.py reader-eval <selected snapshot> <new GRPO run>/checkpoints/grpo-step=10.ckpt <new GRPO run>/checkpoints/grpo-step=25.ckpt <new GRPO run>/checkpoints/grpo-step=50.ckpt --data %q --sample-top 4\n' "$DATA"
    exit 0
fi

read_selected "$sft"
snapshot_runs
uv run projects/gpt/cli.py grpo --sft-ckpt "$selected" --data "$DATA" --name "$NAME"
find_new_run "$NAME"
rl=$READER_RUN
uv run projects/gpt/cli.py reader-eval "$selected" "$rl/checkpoints/grpo-step=10.ckpt" \
    "$rl/checkpoints/grpo-step=25.ckpt" "$rl/checkpoints/grpo-step=50.ckpt" --data "$DATA" --sample-top 4
