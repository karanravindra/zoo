# DeepSeekMoE at the dense ladder's active size: does a mixture of experts change the scaling rate? A cell is `layers:experts:LR multiplier:aux weight`
# and runs as in lr.sh: a constant-LR trunk to 0.8 N (16 tokens per parameter), then a branch that resumes its last checkpoint and decays the LR
# linearly over the last 20% of the steps (to N, 20 tokens per parameter; TPP sets it). The MLP of every layer after the first is MOE_SHARED shared
# experts plus EXPERTS routed ones, of which a token uses MOE_TOP_K, each MOE_EXPERT_MULT of the 4x MLP: 1 + 3 experts of a quarter size are one dense
# MLP's width, so the active parameters and FLOPs per token equal the dense ladder's of shapes.sh and lr.sh (within 0.5%). The steps are the dense
# model's of the same layers (`--max-steps`, not `--tokens-per-param`, which counts the router's few parameters and can round to 250 steps more), so
# the runs compare at equal active compute, tokens and data order. Names: moe-a64-l<layers>-e<experts>k<top k>s<shared>-t<tokens per param>-b2048-x<mult>[-aux<weight>][-trunk].
# CELLS picks the cells (default: the ladder at 32 experts, then at 6 layers the LR bracket, the expert count and the balance-loss weight); TPP, GROUP
# (default moe) and SEED as in lr.sh; DRY=1 prints the commands. Each finished run is also scored on the quick evaluation suite (EVAL: see common.sh).
. "$(dirname "$0")/common.sh"
ASPECT=64
TOKENS_PER_PARAM=${TPP:-20}
TRUNK_TPP=$(python3 -c "print(f'{0.8 * $TOKENS_PER_PARAM:g}')")
GROUP=${GROUP:-moe}
BLOCK=2048
BASE_LR=2e-3  # the width rule's peak at width 256
MOE_TOP_K=3 MOE_SHARED=1 MOE_EXPERT_MULT=0.25  # (shared + top k) x expert mult = 1: the active experts are one dense MLP wide
CELLS=${CELLS:-"4:32:0.7:0.001 6:32:0.7:0.001 8:32:0.7:0.001 6:32:0.5:0.001 6:32:1.0:0.001 6:8:0.7:0.001 6:16:0.7:0.001 6:64:0.7:0.001 6:32:0.7:0.01"}
SEED=${SEED:-0}
TAG=""
if [ "$SEED" != 0 ]; then TAG="-s$SEED"; fi
RUN=${DRY:+echo}
COMMON="--aspect $ASPECT --ff-mult 4 --lr-width-exp 1.0 --warmup 0 --min-lr-ratio 0 --ema 0.999 --tokenizer base --vocab-size 16384 --mix fineweb-edu-5b=1 --doc-mask --block-size $BLOCK --micro-tokens 16384 --seed $SEED --moe-top-k $MOE_TOP_K --moe-shared $MOE_SHARED --moe-expert-mult $MOE_EXPERT_MULT"

# the optimizer steps `pretrain` takes for a tokens-per-parameter budget at the DENSE model of this many layers: steps LAYERS TOKENS_PER_PARAM
steps() {
    (cd projects/gpt && uv run python -c "
import json
from config import Config
n = json.load(open('../../data/gpt/tokens/base-16384/fineweb-edu-5b/train/meta.json'))['length']
print(Config(vocab_size=16384, n_layers=$1, aspect=$ASPECT, ff_mult=4, block_size=$BLOCK, micro_tokens=16384, tokens_per_param=$2).budget_steps(n))")
}

for CELL in $CELLS; do
    IFS=: read -r LAYERS EXPERTS MULT AUX <<< "$CELL"
    LR=$(python3 -c "print(f'{$BASE_LR * $MULT:.3g}')")
    SUFFIX="x$MULT"
    if [ "$AUX" != 0.001 ]; then SUFFIX="$SUFFIX-aux$AUX"; fi  # the default weight is not in the name
    N=$(steps $LAYERS $TOKENS_PER_PARAM)
    S=$(steps $LAYERS $TRUNK_TPP)
    COOLDOWN=$((N - S))
    FLAGS="$COMMON --moe-experts $EXPERTS --moe-aux $AUX"
    TRUNK="$GROUP-a$ASPECT-l$LAYERS-e${EXPERTS}k${MOE_TOP_K}s${MOE_SHARED}-t$TRUNK_TPP-b$BLOCK-$SUFFIX$TAG-trunk"
    $RUN uv run projects/gpt/cli.py pretrain \
        --group $GROUP --name "$TRUNK" --n-layers $LAYERS --lr $LR --max-steps $S $FLAGS && evaluate "$TRUNK"
    BRANCH="$GROUP-a$ASPECT-l$LAYERS-e${EXPERTS}k${MOE_TOP_K}s${MOE_SHARED}-t$TOKENS_PER_PARAM-b$BLOCK-$SUFFIX$TAG"
    CKPT="$(run_dir "$TRUNK")/checkpoints/last.ckpt"
    if [ -z "$DRY" ] && [ ! -f "$CKPT" ]; then
        echo "FAILED: no checkpoint for $TRUNK, so no branch for $CELL" >&2
        continue
    fi
    $RUN uv run projects/gpt/cli.py pretrain \
        --group $GROUP --name "$BRANCH" --n-layers $LAYERS --lr $LR --max-steps $N \
        --cooldown $COOLDOWN --resume "$CKPT" $FLAGS && evaluate "$BRANCH"
done
