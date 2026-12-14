. "$(dirname "$0")/common.sh"  # evaluate NAME: quick evals of each finished run (EVAL=full, EVAL=off)
ASPECT=64
TOKENS_PER_PARAM=20
BLOCK=2048

for LAYERS in 1 2 4 6 8; do
    NAME="anneal-a$ASPECT-l$LAYERS-t$TOKENS_PER_PARAM-b$BLOCK"
    uv run projects/gpt/cli.py pretrain \
        --group anneal --name "$NAME" \
        --aspect $ASPECT --n-layers $LAYERS --ff-mult 4 \
        --lr 2e-3 --lr-width-exp 1.0 \
        --lr-schedule cosine --warmup 0 --min-lr-ratio 0 --ema 0.999 \
        --tokenizer base --vocab-size 16384 --mix fineweb-edu-5b=1 \
        --doc-mask --block-size $BLOCK --micro-tokens 16384 --tokens-per-param $TOKENS_PER_PARAM && evaluate "$NAME"
done
