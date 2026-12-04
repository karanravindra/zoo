#!/bin/bash
# SwiGLU hidden size (--ff-mult, the hidden size as a multiple of the width) for the 8 x 384 and 6 x 512 shapes, Muon, block 2048,
# constant LR + EMA, warmup 200, batch 32,768, input projection, document mask, sliding window 512 with the second-to-last layer
# global. W&B group "ffn-ratio".
#
#   projects/gpt/sweeps/ffn_ratio.sh        the 6 runs, then the evals
#   DRY=1 projects/gpt/sweeps/ffn_ratio.sh  print the commands, run nothing
#
# ff-mult 2, 4 and 6 against the default (8/3, about 2.67 x the width, Llama's choice), which is in "muon-lr-width" (8 x 384, Muon LR 1e-3)
# and "shape-ladder" (6 x 512, Muon LR 0.7e-3). Each run gets the default's FLOPs budget (20 tokens per parameter of the default), so a
# wider MLP trains on fewer tokens. The LR is the default's: a wider or narrower MLP may want another, which one point cannot show.

cd "$(dirname "$0")/../../.." || exit 1

CORPUS=.builds/tmp1t0hnt13
LOGS=/tmp/gpt-ffn-ratio
IDS=$LOGS/runs.tsv
mkdir -p $LOGS

# train LAYERS DIM MUON_LR FLOPS FF_MULT
train() {
  layers=$1; dim=$2; muon_lr=$3; flops=$4; ff=$5
  adam_lr=$(python3 -c "print(f'{4e-3 * 256 / $dim:.2g}')")
  name="d$dim-L$layers-ff$ff-muon-lr$muon_lr"
  echo "== $name"
  command=(uv run projects/gpt/cli.py pretrain
    --name "$name" --group ffn-ratio --dataset fineweb-edu-4k --corpus-build "$CORPUS"
    --input-proj --doc-mask --block-size 2048 --n-layers "$layers" --dim "$dim" --global-layers "$((layers - 1))" --ff-mult "$ff"
    --optimizer muon --muon-lr "$muon_lr" --lr "$adam_lr" --global-batch 32768 --micro-tokens 65536 --max-flops "$flops")
  if [ -n "$DRY" ]; then echo "${command[@]}"; return 0; fi
  "${command[@]}" < /dev/null > "$LOGS/$name.log" 2>&1 || { echo "   failed, see $LOGS/$name.log"; return 1; }
  printf "%s\t%s\n" "$name" "$(grep -m1 -oP '^Run \K[0-9a-f]{8}' "$LOGS/$name.log")" >> $IDS
}

for ff in 2 4 6; do train 8 384 1e-3 3.82e16 $ff; done
for ff in 2 4 6; do train 6 512 0.7e-3 6.6e16 $ff; done

echo "evals"
[ -n "$DRY" ] && exit 0
uv run projects/gpt/cli.py eval $(cut -f2 $IDS | sed 's#^#runs/gpt/#') --batch-tokens 16384 > $LOGS/eval.log 2>&1 || echo "   evals failed, see $LOGS/eval.log"
