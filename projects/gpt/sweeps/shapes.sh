for DIM in 64 128 192 ; do
    for LAYERS in 1 2 4 8 16 24; do
        uv run projects/gpt/cli.py pretrain \
            --group shapes \
            --dim $DIM --n-layers $LAYERS --ff-mult 4 \
            --warmup 0 --min-lr-ratio 0 --ema 0.999 \
            --dataset fineweb-edu-4k --doc-mask --block-size 256 --tokens-per-param 40
    done
done
