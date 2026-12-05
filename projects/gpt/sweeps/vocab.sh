#!/usr/bin/env bash
# Vocabulary size at equal compute, on the same text: 5 sizes x 3 model sizes = 15 runs, one after another.
# Read the result as val/bpb (and val/bpb/<source>) against val/flops: a per-token loss does not compare across vocabularies.
# The model body (n_layers x aspect 64), the batch and the FLOPs budget (the output projection is in it) are the same across
# sizes, and so are the validation texts. 2e16 FLOPs is at most one pass over the 500M-token sources for all 15 runs; more
# needs more text (`download --tokens`), or pretrain warns that the budget is capped.
#
#   bash projects/gpt/sweeps/vocab.sh                       # the full sweep
#   DRY=1 bash projects/gpt/sweeps/vocab.sh                 # print the commands only
#   LAYERS="4" VOCABS="4096 32768" bash .../vocab.sh        # a subset
#   FLOPS=5e15 bash .../vocab.sh                            # another budget
# A failed run is reported at the end and does not stop the rest.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."  # the repo root, wherever the script is called from

LAYERS=${LAYERS:-"4 6 8"}
VOCABS=${VOCABS:-"4096 8192 16384 24576 32768"}
FLOPS=${FLOPS:-2e16}
BATCH=${BATCH:-16384 32768}  # tokens per optimizer step, pinned so a change of the default cannot split the sweep

failed=()
for layers in $LAYERS; do
    for vocab in $VOCABS; do
        name="vocab-$vocab-l$layers"  # for the failure report only: the run keeps its generated name, since the config says the same
        cmd=(uv run projects/gpt/cli.py pretrain
            --group vocab --tags phase1
            --tokenizer base --vocab-size "$vocab" --mix fineweb-edu=1
            --val-sources fineweb-edu,wiki,code,math,books,chat
            --n-layers "$layers" --aspect 64 --global-batch "$BATCH" --max-flops "$FLOPS")
        if [ -n "${DRY:-}" ]; then
            echo "${cmd[@]}"
        elif ! "${cmd[@]}"; then
            echo "FAILED: $name" >&2
            failed+=("$name")
        fi
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "${#failed[@]} run(s) failed: ${failed[*]}" >&2
    exit 1
fi
