#!/usr/bin/env bash
# Vocabulary size at equal tokens per parameter, same text. Compare val/bpb against val/flops.
# DRY=1 prints the commands; FORCE=1 reruns runs that already finished on W&B; LAYERS, VOCABS, TOKENS_PER_PARAM, BATCH override the defaults.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."  # the repo root, wherever the script is called from

LAYERS=${LAYERS:-"1 2 3 4 6 8 10"}
VOCABS=${VOCABS:-"4096 8192 16384 24576 32768"}
TOKENS_PER_PARAM=${TOKENS_PER_PARAM:-20}
BATCH=${BATCH:-16384}  # tokens per optimizer step, pinned so a change of the default cannot split the sweep
EVAL_FLAGS=${EVAL_FLAGS---quick}  # flags for the eval after each run: a quick one unless set, EVAL_FLAGS= for the full suite

# The names of the finished runs in the W&B project gpt, group vocab, one query for the whole sweep (the entity is the
# logged-in one, or WANDB_ENTITY). If W&B cannot be reached nothing is skipped, with a warning: FORCE=1 or DRY=1 skip the query.
finished=""
if [ -z "${FORCE:-}" ] && [ -z "${DRY:-}" ]; then
    if ! finished=$(uv run python -I - <<'EOF'
import wandb

api = wandb.Api(timeout=30)
for run in api.runs(f"{api.default_entity}/gpt", filters={"group": "vocab"}):
    if run.state == "finished":
        print(run.name)
EOF
    ); then
        echo "WARNING: could not list the finished runs on W&B (WANDB_API_KEY, WANDB_ENTITY, network?): nothing is skipped" >&2
        finished=""
    fi
fi

# Score a finished run with `cli.py eval`: the run folder is the newest one under the runs root whose config.json has this name.
run_eval() {
    local dir
    dir=$(python3 -I - "${ZOO_RUNS_ROOT:-runs}/gpt" "$1" <<'EOF'
import json, sys
from pathlib import Path
hits = []
for path in Path(sys.argv[1]).glob("*/config.json"):
    try:
        if json.loads(path.read_text())["config"].get("name") == sys.argv[2]:
            hits.append((path.stat().st_mtime, path.parent))
    except (OSError, ValueError, KeyError):
        pass
print(max(hits)[1]) if hits else sys.exit(1)
EOF
    ) || { echo "no run folder named $1" >&2; return 1; }
    uv run projects/gpt/cli.py eval "$dir" $EVAL_FLAGS
}

failed=()
for layers in $LAYERS; do
    for vocab in $VOCABS; do
        name="vocab-$vocab-l$layers-t$TOKENS_PER_PARAM"  # the W&B run name (unset, W&B picks a random one), and the failure report's
        if grep -Fxq -- "$name" <<<"$finished"; then
            echo "skip $name: finished on W&B (FORCE=1 to run it again)" >&2
            continue
        fi
        cmd=(uv run projects/gpt/cli.py pretrain
            --group vocab --name "$name" --tags phase1
            --tokenizer base --vocab-size "$vocab" --mix fineweb-edu=1
            --val-sources fineweb-edu,wiki,code,math,books,chat
            --n-layers "$layers" --aspect 64 --global-batch "$BATCH" --tokens-per-param "$TOKENS_PER_PARAM")
        if [ -n "${DRY:-}" ]; then
            echo "${cmd[@]}"
            echo "uv run projects/gpt/cli.py eval <run folder of $name> $EVAL_FLAGS"
        elif ! "${cmd[@]}"; then
            echo "FAILED: $name" >&2
            failed+=("$name")
        elif ! run_eval "$name"; then
            echo "EVAL FAILED: $name" >&2
            failed+=("$name (eval)")
        fi
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "${#failed[@]} run(s) failed: ${failed[*]}" >&2
    exit 1
fi
