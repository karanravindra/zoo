#!/bin/bash
# Context length vs compute: block size against FLOPs budget, for the 6-layer, 256-wide model (input projection, document mask,
# sliding window 512 with layer 5 global). W&B group "ctx-sweep".
#
#   projects/gpt/sweeps/ctx_compute.sh                  run everything (hours)
#   BLOCKS="2048 4096" projects/gpt/sweeps/ctx_compute.sh   only some block sizes
#   DRY=1 projects/gpt/sweeps/ctx_compute.sh            print the commands, run nothing
#
# For each block size:
#   3e15                       from scratch (about 10 tokens per parameter)
#   1e16 -> 3e16 -> 1e17 -> 3e17   one chain: each budget resumes the previous one's last checkpoint (constant LR, so a run to a
#                              larger budget passes through the smaller ones). Blocks 512 and 1024 stop at 1e17.
# Block 3072 takes 33,792 tokens per step (11 windows), since 32,768 is not a multiple of 3072.

cd "$(dirname "$0")/../../.." || exit 1

# Longer and longer builds of the FineWeb-Edu corpus (each a prefix of the next; see the README). These ids are local to this machine.
CORPUS_1B=.builds/tmp2lpcg7nr     # 1e16 and 3e16
CORPUS_3B=.builds/tmp1t0hnt13     # 1e17
CORPUS_13B=.builds/tmp7jiof76x    # 3e17
LOGS=/tmp/gpt-ctx-sweep
mkdir -p $LOGS

# train BLOCK BUDGET TOKENS_PER_STEP CORPUS [PARENT_RUN_ID]  ->  sets RUN_ID to the new run's id
train() {
  block=$1; budget=$2; batch=$3; corpus=$4; parent=$5
  name="flops${budget}-blk${block}-batch$(printf "%'d" "$batch" | tr ',' '_')"
  echo "== $name ${parent:+(resumes $parent)}"

  command=(uv run projects/gpt/cli.py pretrain
    --name "$name" --group ctx-sweep --dataset fineweb-edu-4k
    --input-proj --doc-mask --global-layers 5
    --block-size "$block" --max-flops "$budget" --global-batch "$batch" --micro-tokens 65536
    --corpus-build "$corpus")
  [ -n "$parent" ] && command+=(--resume "runs/gpt/$parent/checkpoints/last.ckpt")

  if [ -n "$DRY" ]; then echo "${command[@]}"; RUN_ID=dry-run; return 0; fi
  "${command[@]}" > "$LOGS/$name.log" 2>&1 || { echo "   failed, see $LOGS/$name.log"; return 1; }
  RUN_ID=$(grep -m1 -oP '^Run \K[0-9a-f]{8}' "$LOGS/$name.log")
}

for block in ${BLOCKS:-512 1024 2048 3072 4096}; do
  batch=32768
  [ "$block" = 3072 ] && batch=33792

  train $block 3e15 $batch $CORPUS_1B

  train $block 1e16 $batch $CORPUS_1B  || continue
  train $block 3e16 $batch $CORPUS_1B  $RUN_ID || continue
  train $block 1e17 $batch $CORPUS_3B  $RUN_ID || continue

  if [ "$block" -ge 2048 ]; then
    train $block 3e17 $batch $CORPUS_13B $RUN_ID
  fi
done
