ASPECT=64
TOKENS_PER_PARAM=20

for LAYERS in 1 2 4 6 8 10 12; do
    uv run projects/gpt/cli.py pretrain \
        --group shapes --name "shapes-a$ASPECT-l$LAYERS-t$TOKENS_PER_PARAM" \
        --aspect $ASPECT --n-layers $LAYERS --ff-mult 4 \
        --lr 2e-3 --lr-width-exp 1.0 \
        --warmup 0 --min-lr-ratio 0 --ema 0.999 \
        --tokenizer base --vocab-size 16384 --mix fineweb-edu-5b=1 \
        --doc-mask --block-size 256 --tokens-per-param $TOKENS_PER_PARAM
done
