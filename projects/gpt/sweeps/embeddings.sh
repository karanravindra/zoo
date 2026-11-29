#!/bin/bash
# Embeddings: the tied baseline, untied embeddings, and tied embeddings with an input projection. Same model, data and 7,500 steps for
# each (block 256, 32,768 tokens per step, document mask). W&B group "embeddings".
#
#   projects/gpt/sweeps/embeddings.sh            run the three (a few minutes each)
#   DRY=1 projects/gpt/sweeps/embeddings.sh      print the commands, run nothing

cd "$(dirname "$0")/../../.." || exit 1
CORPUS=.builds/tmp2lpcg7nr   # the 1B-token build of the corpus; this id is local to this machine

# train NAME [extra flags]
train() {
  name=$1; shift
  echo "== $name"
  ${DRY:+echo} uv run projects/gpt/cli.py pretrain --name "$name" --group embeddings --dataset fineweb-edu-4k \
    --corpus-build $CORPUS --block-size 256 --global-batch 32768 --max-steps 7500 --doc-mask "$@"
}

train "tied-baseline"
train "untied"                  --no-tie-embeddings
train "tied + input projection" --input-proj
