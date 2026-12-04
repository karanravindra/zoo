#!/bin/bash
# Muon learning rate at two sizes, and the batch size at the small one (block 2048, input projection, document mask, sliding window
# 512 with the layer before the last global, constant LR + EMA, warmup 200, Muon). W&B group "muon-lr-width".
#
#   projects/gpt/sweeps/muon_lr_width.sh all       small, large, fill, extend, in that order (hours)
#   projects/gpt/sweeps/muon_lr_width.sh small     the 6 x 256 model (5.9M): one corner run of the Muon vs AdamW grid, and the batch size
#   projects/gpt/sweeps/muon_lr_width.sh large     the 8 x 384 model (15.9M): a Muon LR grid at 3.8e16 FLOPs (about 20 tokens per parameter)
#   projects/gpt/sweeps/muon_lr_width.sh edges     is the best large-model Muon LR on the edge of its grid? and which run would fix it
#   projects/gpt/sweeps/muon_lr_width.sh fill      run that run (up to 2 rounds, stopping as soon as the best is inside the grid)
#   projects/gpt/sweeps/muon_lr_width.sh extend    the best large run continues to 7.6e16, then 1.53e17 (about 40 and 80 tokens per parameter)
#   DRY=1 projects/gpt/sweeps/muon_lr_width.sh all       print the commands, run nothing
#
# Small model: Muon LR 2e-3 with the AdamW group (embedding, input projection, norms) at 8e-3 closes the one corner of the Muon vs AdamW
# grid (group "muon-vs-adamw"); then batch 16k, 64k and 128k tokens x Muon LR 1, 2 and 4e-3, all at 6e15 FLOPs (the 32k batch is in that grid).
# Large model: Muon LR 0.5, 1, 2 and 4e-3, the AdamW group at 2.7e-3 (4e-3 x 256/384, the small model's best scaled by width), on the 3B-token
# corpus build, since 1.53e17 FLOPs is 1.27B tokens. A run to a larger budget resumes the smaller one's last checkpoint (constant LR).

cd "$(dirname "$0")/../../.." || exit 1

CORPUS_1B=.builds/tmp2lpcg7nr
CORPUS_3B=.builds/tmp1t0hnt13
LOGS=/tmp/gpt-muon-lr-width
RESULTS=$LOGS/large.tsv     # MUON_LR, run id, val/bpb of the 3.8e16 run (written by `large`/`fill`, read by `edges`, `fill` and `extend`)
GROUP=muon-lr-width
SMALL=(--n-layers 6 --dim 256 --global-layers 5)
LARGE=(--n-layers 8 --dim 384 --global-layers 7)
mkdir -p $LOGS

# train NAME BUDGET CORPUS [--flags...] [-- PARENT_RUN_ID]  ->  sets RUN_ID to the new run's id
train() {
  name=$1; budget=$2; corpus=$3; shift 3
  flags=(); parent=""
  while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then parent=$2; break; fi
    flags+=("$1"); shift
  done
  echo "== $name ${parent:+(resumes $parent)}"

  command=(uv run projects/gpt/cli.py pretrain
    --name "$name" --group $GROUP --dataset fineweb-edu-4k
    --input-proj --doc-mask --block-size 2048 --max-flops "$budget" --micro-tokens 65536
    --optimizer muon --corpus-build "$corpus" "${flags[@]}")
  [ -n "$parent" ] && command+=(--resume "runs/gpt/$parent/checkpoints/last.ckpt")

  if [ -n "$DRY" ]; then echo "${command[@]}"; RUN_ID=dry-run; return 0; fi
  "${command[@]}" < /dev/null > "$LOGS/$name.log" 2>&1 || { echo "   failed, see $LOGS/$name.log"; return 1; }
  RUN_ID=$(grep -m1 -oP '^Run \K[0-9a-f]{8}' "$LOGS/$name.log")
}

# The last validation val/bpb of a run, from its local metrics.csv.
final_bpb() {
  python3 - "$1" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(f"runs/gpt/{sys.argv[1]}/csv/metrics.csv")) if r.get("val/bpb")]
print(rows[-1]["val/bpb"])
PY
}

large_run() {  # large_run MUON_LR  ->  one 3.8e16 run of the large model; records it
  muon_lr=$1
  train "large-muon-lr$muon_lr-flops3.8e16" 3.8e16 $CORPUS_3B "${LARGE[@]}" --global-batch 32768 --muon-lr "$muon_lr" --lr 2.7e-3 || return 1
  [ -n "$DRY" ] || printf "%s\t%s\t%s\n" "$muon_lr" "$RUN_ID" "$(final_bpb "$RUN_ID")" >> $RESULTS
}

small() {
  train "small-muon-lr2e-3-adamlr8e-3-flops6e15" 6e15 $CORPUS_1B "${SMALL[@]}" --global-batch 32768 --muon-lr 2e-3 --lr 8e-3
  for batch in 16384 65536 131072; do
    for muon_lr in 1e-3 2e-3 4e-3; do
      train "small-muon-lr$muon_lr-batch$batch-flops6e15" 6e15 $CORPUS_1B "${SMALL[@]}" --global-batch $batch --muon-lr $muon_lr --lr 4e-3
    done
  done
}

large() {
  : > $RESULTS
  for muon_lr in 0.5e-3 1e-3 2e-3 4e-3; do large_run $muon_lr; done
  echo "Large grid done; best first:"; sort -t$'\t' -k3 -g $RESULTS
}

# The next Muon LR to try when the best is on the edge of its grid (half the lowest, or double the highest): empty when it is inside.
missing() {
  python3 - $RESULTS <<'PY'
import csv, sys
rows = [(float(lr), float(b)) for lr, _, b in csv.reader(open(sys.argv[1]), delimiter="\t")]
best = min(rows, key=lambda r: r[1])[0]
values = sorted(lr for lr, _ in rows)
if best == values[0]:
    print(f"{best / 2:g}")
elif best == values[-1]:
    print(f"{best * 2:g}")
PY
}

edges() {
  next=$(missing) || return 1
  best=$(sort -t$'\t' -k3 -g $RESULTS | head -1 | cut -f1)
  if [ -z "$next" ]; then echo "The best large-model Muon LR ($best) is inside its grid."; return 0; fi
  echo "The best large-model Muon LR ($best) is on the edge of its grid; the next run is Muon LR $next."
}

fill() {
  for _ in 1 2; do
    next=$(missing) || return 1
    [ -z "$next" ] && break
    large_run "$next" || return 1
  done
  edges
}

extend() {
  parent=$(sort -t$'\t' -k3 -g $RESULTS | head -1 | cut -f1,2)   # MUON_LR and run id of the lowest val/bpb
  muon_lr=${parent%%$'\t'*}; parent=${parent##*$'\t'}
  flags=("${LARGE[@]}" --global-batch 32768 --muon-lr "$muon_lr" --lr 2.7e-3)
  train "large-muon-lr$muon_lr-flops7.6e16" 7.6e16 $CORPUS_3B "${flags[@]}" -- "$parent" || return 1
  train "large-muon-lr$muon_lr-flops1.53e17" 1.53e17 $CORPUS_3B "${flags[@]}" -- "$RUN_ID"
}

case "$1" in
  all) small; large; fill; extend ;;
  small) small ;;
  large) large ;;
  edges) edges ;;
  fill) fill ;;
  extend) extend ;;
  *) echo "usage: $0 all|small|large|edges|fill|extend"; exit 1 ;;
esac
