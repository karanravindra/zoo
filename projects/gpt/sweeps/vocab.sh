# Vocabulary size at equal compute, on the same text: 5 sizes x 3 model sizes = 15 runs, one after another.
# Read the result as val/bpb (and val/bpb/<source>) against val/flops: a per-token loss does not compare across vocabularies.
# The model body (n_layers x aspect 64) and the FLOPs budget (the output projection is in it) are the same across sizes, and so
# are the validation texts. 2e16 FLOPs is at most one pass over the 500M-token sources for all 15 runs; more needs more text
# (`download --tokens`), or pretrain warns that the budget is capped. DRY=1 prints the commands.
for LAYERS in 4 6 8; do
    for VOCAB in 4096 8192 16384 24576 32768; do
        cmd=(uv run projects/gpt/cli.py pretrain
            --group vocab --name "vocab-$VOCAB-l$LAYERS"
            --tokenizer base --vocab-size $VOCAB --mix fineweb-edu=1
            --val-sources fineweb-edu,wiki,code,math,books,chat
            --n-layers $LAYERS --aspect 64 --max-flops 2e16)
        if [ -n "$DRY" ]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
    done
done
