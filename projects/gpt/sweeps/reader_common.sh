#!/usr/bin/env bash
# Shared reader launcher helpers; sourced from the repository root.
shopt -s nullglob
RUNS=${ZOO_RUNS_ROOT:-runs}/gpt
DATA=${ZOO_DATA_ROOT:-data}/gpt/sft/reader-v1.json

snapshot_runs() {
    declare -gA before=()
    local dir
    for dir in "$RUNS"/*/; do before["$dir"]=1; done
}

find_new_run() {
    local name=$1 dir
    local -a new=()
    for dir in "$RUNS"/*/; do
        [[ ${before["$dir"]+present} ]] || new+=("${dir%/}")
    done
    if (( ${#new[@]} != 1 )); then
        echo "FAILED: expected exactly one new run directory in $RUNS, found ${#new[@]}" >&2
        return 1
    fi
    uv run python - "${new[0]}/config.json" "$name" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    config = json.load(f)
if config["config"].get("name") != sys.argv[2]:
    raise SystemExit("FAILED: new run has an unexpected name")
PY
    READER_RUN=${new[0]}
}

read_selected() {
    local run=$1 checkpoints
    local -a lines
    mapfile -t lines < "$run/reader_eval/selected.txt"
    if (( ${#lines[@]} != 1 )) || [[ ${lines[0]:-} != /* || ! -f ${lines[0]:-} ]]; then
        echo "FAILED: selected.txt must contain one absolute path to an existing checkpoint" >&2
        return 1
    fi
    checkpoints=$(realpath -e -- "$run/checkpoints")
    selected=$(realpath -e -- "${lines[0]}")
    if [[ $selected != "$checkpoints/"*.ckpt ]]; then
        echo "FAILED: selected checkpoint is not in $run/checkpoints" >&2
        return 1
    fi
}
