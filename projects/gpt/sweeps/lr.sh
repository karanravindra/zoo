# Peak-LR bracket for trunk + cooldown. A cell is a constant-LR trunk to 0.8 N (16 tokens per parameter), then a branch that resumes
# its last checkpoint and decays the LR linearly over the remaining 20% of the steps (to N, 20 tokens per parameter; TPP sets it). The trunk
# stays extendable (`--resume` it to a longer run); the branch is the annealed readout. The x1.0 cell is the width rule of shapes.sh.
# LAYER_LIST and MULT_LIST pick the cells (sizes, multipliers of the rule); FP8=tensorwise runs the block Linears in float8 (the run names
# end in -fp8); TPP=n sets the budget in tokens per parameter (the trunk gets 0.8 of it), GROUP the W&B group and the name prefix (default lr), SEED=n sets the seed (default 0; a seed other than the default ends the names in -s<n>); DRY=1 prints the commands.
# Each finished run, trunk and branch, is also scored on the quick evaluation suite (EVAL=full, EVAL=off: see common.sh).
. "$(dirname "$0")/common.sh"
ASPECT=64
TOKENS_PER_PARAM=${TPP:-20}
TRUNK_TPP=$(python3 -c "print(f'{0.8 * $TOKENS_PER_PARAM:g}')")
GROUP=${GROUP:-lr}
BLOCK=2048
BASE_LR=2e-3  # the width rule's peak at width 256
LAYER_LIST=${LAYER_LIST:-"6 8"}
MULT_LIST=${MULT_LIST:-"0.5 0.7 1.0 1.4"}
FP8=${FP8:-off}
if [ "$FP8" = off ]; then TAG=""; UVRUN="uv run"; else TAG="-fp8"; UVRUN="uv run --group gpt"; fi  # torchao is in the gpt group
SEED=${SEED:-0}
if [ "$SEED" != 0 ]; then TAG="$TAG-s$SEED"; fi
RUN=${DRY:+echo}
COMMON="--aspect $ASPECT --ff-mult 4 --lr-width-exp 1.0 --warmup 0 --min-lr-ratio 0 --ema 0.999 --tokenizer base --vocab-size 16384 --mix fineweb-edu-5b=1 --doc-mask --block-size $BLOCK --micro-tokens 16384 --fp8 $FP8 --seed $SEED"

# the optimizer steps `pretrain` takes for a tokens-per-parameter budget at this size
steps() {
    (cd projects/gpt && uv run python -c "
import json
from config import Config
n = json.load(open('../../data/gpt/tokens/base-16384/fineweb-edu-5b/train/meta.json'))['length']
print(Config(vocab_size=16384, n_layers=$1, aspect=$ASPECT, ff_mult=4, block_size=$BLOCK, micro_tokens=16384, tokens_per_param=$2).budget_steps(n))")
}

for LAYERS in $LAYER_LIST; do
    N=$(steps $LAYERS $TOKENS_PER_PARAM)
    S=$(steps $LAYERS $TRUNK_TPP)
    COOLDOWN=$((N - S))
    for MULT in $MULT_LIST; do
        LR=$(python3 -c "print(f'{$BASE_LR * $MULT:.3g}')")
        TRUNK="$GROUP-a$ASPECT-l$LAYERS-t$TRUNK_TPP-b$BLOCK-x$MULT$TAG-trunk"
        $RUN $UVRUN projects/gpt/cli.py pretrain \
            --group $GROUP --name "$TRUNK" --n-layers $LAYERS --lr $LR --tokens-per-param $TRUNK_TPP $COMMON && evaluate "$TRUNK"
        BRANCH="$GROUP-a$ASPECT-l$LAYERS-t$TOKENS_PER_PARAM-b$BLOCK-x$MULT$TAG"
        CKPT="$(run_dir "$TRUNK")/checkpoints/last.ckpt"
        if [ -z "$DRY" ] && [ ! -f "$CKPT" ]; then
            echo "FAILED: no checkpoint for $TRUNK, so no branch for x$MULT at $LAYERS layers" >&2
            continue
        fi
        $RUN $UVRUN projects/gpt/cli.py pretrain \
            --group $GROUP --name "$BRANCH" --n-layers $LAYERS --lr $LR --tokens-per-param $TOKENS_PER_PARAM \
            --cooldown $COOLDOWN --resume "$CKPT" $COMMON && evaluate "$BRANCH"
    done
done
