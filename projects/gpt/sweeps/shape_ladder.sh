#!/bin/bash
# Depth x width for Muon, the Muon LR at each shape, and two global layers (block 2048, input projection, document mask, sliding window 512,
# constant LR + EMA, warmup 200, 20 tokens per parameter). W&B group "shape-ladder".
#
#   projects/gpt/sweeps/shape_ladder.sh all        waves A to E, then the evals (about 10 hours)
#   projects/gpt/sweeps/shape_ladder.sh A|B|C|D|E|evals    one wave
#   DRY=1 projects/gpt/sweeps/shape_ladder.sh all  print the commands, run nothing
#
# The 3 x 3 grid: width 256, 384, 512 against 3, 6, 12 layers (the 6 x 256 cell is done: group "muon-vs-adamw").
#   A  LR grids of three points, 2x apart: d256 with 3 and 12 layers, d384 and d512 with 6; then one more point where a best is on a grid's edge
#   B  the other four cells, each at the LR rule from A: the width's best LR at 6 layers times the depth effect measured at d256
#   C  two global layers instead of one, at 8 x 384 (equal FLOPs): {1,8} {4,8} {7,8} {4,7}   (the one-global run is in muon_lr_width.sh)
#   D  the same at 12 x 384: {6,12} {11,12}                                                   (the one-global run is wave B's)
#   E  batch 64k tokens at 8 x 384, Muon LR 1.4e-3 and 2.8e-3
# The global layer of a shape is its second-to-last layer. The AdamW group (embedding, input projection, norms) is at 4e-3 x 256 / dim.

cd "$(dirname "$0")/../../.." || exit 1

CORPUS=.builds/tmp1t0hnt13   # the 3B-token build (the largest run is 0.8B tokens)
GROUP=shape-ladder
LOGS=${LOGS:-/tmp/gpt-shape-ladder}
GRID=$LOGS/grid.tsv          # WIDTH, LAYERS, MUON LR, run id, val/bpb: every run of the grid (A and B); `best_lr` and `edges` read it
RUNS=$LOGS/runs.tsv          # WAVE, name, run id: every run of the sweep, for the evals
mkdir -p $LOGS

# 6 x 256 at the three LRs of the Muon vs AdamW grid, so the width-256 curves have their middle point
[ -s $GRID ] || printf "256\t6\t1e-3\tfc5d06ef\t1.3677\n256\t6\t2e-3\t8f458e58\t1.3593\n256\t6\t4e-3\t43fcebcd\t1.3668\n" > $GRID

# budget LAYERS DIM: 20 tokens per parameter, in FLOPs (the shape with its one global layer)
budget() {
  uv run python - "$1" "$2" <<'PY'
import sys
sys.path.insert(0, "projects/gpt")
from config import Config
layers, dim = int(sys.argv[1]), int(sys.argv[2])
c = Config(vocab_size=4096, block_size=2048, input_proj=True, doc_mask=True, global_layers=str(layers - 1), window=512, dim=dim, n_layers=layers)
print(f"{20 * c.n_params * c.train_flops_per_token:.3g}")
PY
}

# train WAVE NAME LAYERS DIM GLOBAL MUON_LR BATCH [BUDGET]  ->  sets RUN_ID
train() {
  wave=$1; name=$2; layers=$3; dim=$4; global=$5; muon_lr=$6; batch=$7; flops=${8:-$(budget "$layers" "$dim")}
  adam_lr=$(python3 -c "print(f'{4e-3 * 256 / $dim:.2g}')")
  micro=65536; [ "$dim" = 512 ] && [ "$layers" = 12 ] && micro=16384   # 8 sequences per micro-batch: 16 do not fit next to the other GPU users
  echo "== $name"

  command=(uv run projects/gpt/cli.py pretrain
    --name "$name" --group $GROUP --dataset fineweb-edu-4k --corpus-build "$CORPUS"
    --input-proj --doc-mask --block-size 2048 --n-layers "$layers" --dim "$dim" --global-layers "$global"
    --optimizer muon --muon-lr "$muon_lr" --lr "$adam_lr" --global-batch "$batch" --micro-tokens $micro --max-flops "$flops")

  if [ -n "$DRY" ]; then echo "${command[@]}"; RUN_ID=dry-run; return 0; fi
  "${command[@]}" < /dev/null > "$LOGS/$name.log" 2>&1 || { echo "   failed, see $LOGS/$name.log"; return 1; }
  RUN_ID=$(grep -m1 -oP '^Run \K[0-9a-f]{8}' "$LOGS/$name.log")
  printf "%s\t%s\t%s\n" "$wave" "$name" "$RUN_ID" >> $RUNS
}

final_bpb() {
  python3 - "$1" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(f"runs/gpt/{sys.argv[1]}/csv/metrics.csv")) if r.get("val/bpb")]
print(rows[-1]["val/bpb"])
PY
}

# grid_run WAVE LAYERS DIM MUON_LR: a run of the 3 x 3 grid at 32k tokens per step, recorded in the grid
grid_run() {
  wave=$1; layers=$2; dim=$3; muon_lr=$4
  train "$wave" "d$dim-L$layers-muon-lr$muon_lr" "$layers" "$dim" "$((layers - 1))" "$muon_lr" 32768 || return 1
  [ -n "$DRY" ] || printf "%s\t%s\t%s\t%s\t%s\n" "$dim" "$layers" "$muon_lr" "$RUN_ID" "$(final_bpb "$RUN_ID")" >> $GRID
}

# best_lr DIM LAYERS: the Muon LR at the minimum of a parabola through the three points around the lowest val/bpb (in log2 of the LR),
# or that point's own LR when it is on the edge of the grid
best_lr() {
  python3 - "$GRID" "$1" "$2" <<'PY'
import csv, math, sys
dim, layers = sys.argv[2], sys.argv[3]
rows = sorted((float(lr), float(b)) for d, l, lr, _, b in csv.reader(open(sys.argv[1]), delimiter="\t") if d == dim and l == layers)
i = min(range(len(rows)), key=lambda k: rows[k][1])
lr = rows[i][0]
if 0 < i < len(rows) - 1:
    (x0, y0), (x1, y1), (x2, y2) = [(math.log2(a), b) for a, b in rows[i - 1 : i + 2]]
    if y0 - 2 * y1 + y2 > 0:  # a minimum, not a maximum
        x = x1 + 0.5 * (x1 - x0) * (y0 - y2) / (y0 - 2 * y1 + y2)
        lr = 2 ** min(max(x, x0), x2)
print(f"{lr:.2g}")
PY
}

# edge DIM LAYERS: the next LR to try when the best run of a grid is on its edge (half the lowest, or double the highest); empty when inside
edge() {
  python3 - "$GRID" "$1" "$2" <<'PY'
import csv, sys
dim, layers = sys.argv[2], sys.argv[3]
rows = sorted((float(lr), float(b)) for d, l, lr, _, b in csv.reader(open(sys.argv[1]), delimiter="\t") if d == dim and l == layers)
best = min(rows, key=lambda r: r[1])[0]
if best == rows[0][0]:
    print(f"{best / 2:.2g}")
elif best == rows[-1][0]:
    print(f"{best * 2:.2g}")
PY
}

waveA() {
  for lr in 1e-3 2e-3 4e-3; do grid_run A 3 256 $lr; done
  for lr in 1e-3 2e-3 4e-3; do grid_run A 12 256 $lr; done
  for lr in 0.5e-3 1e-3 2e-3; do grid_run A 6 384 $lr; done
  for lr in 0.35e-3 0.7e-3 1.4e-3; do grid_run A 6 512 $lr; done
  for shape in "256 3" "256 12" "384 6" "512 6"; do   # one more point where a best is on its grid's edge
    set -- $shape; next=$(edge "$1" "$2")
    [ -n "$next" ] && { echo "edge: d$1 L$2 best is on the edge of its grid; next Muon LR $next"; grid_run A "$2" "$1" "$next"; }
  done
}

waveB() {
  d256_6=$(best_lr 256 6)
  for cell in "3 384" "3 512" "12 384" "12 512"; do
    set -- $cell; layers=$1; dim=$2
    depth_effect=$(python3 -c "print($(best_lr 256 "$layers") / $d256_6)")   # best LR at d256 with this depth over the one at 6 layers
    lr=$(python3 -c "print(f'{$(best_lr "$dim" 6) * $depth_effect:.2g}')")
    echo "rule: d$dim L$layers Muon LR $lr (width's best at 6 layers x depth effect $depth_effect)"
    grid_run B "$layers" "$dim" "$lr"
  done
}

waveC() {
  flops=$(budget 8 384)
  for global in 1,8 4,8 7,8 4,7; do
    train C "d384-L8-global$global-muon-lr1e-3" 8 384 "$global" 1e-3 32768 "$flops"
  done
}

waveD() {
  lr=$(grep -P "^384\t12\t" $GRID | head -1 | cut -f3)   # wave B's one-global run at 12 x 384
  flops=$(budget 12 384)
  for global in 6,12 11,12; do
    train D "d384-L12-global$global-muon-lr$lr" 12 384 "$global" "${lr:-1e-3}" 32768 "$flops"
  done
}

waveE() {
  flops=$(budget 8 384)
  for lr in 1.4e-3 2.8e-3; do
    train E "d384-L8-batch65536-muon-lr$lr" 8 384 7 "$lr" 65536 "$flops"
  done
}

# Scores the best run of each wave-A grid, wave B, C and D (not E): the loss sets, blimp and the rest, EMA weights
evals() {
  ids=$(python3 - $GRID $RUNS <<'PY'
import csv, sys
grid = [r for r in csv.reader(open(sys.argv[1]), delimiter="\t")]
runs = [r for r in csv.reader(open(sys.argv[2]), delimiter="\t")]
chosen = []
for shape in sorted({(d, l) for d, l, *_ in grid} - {("256", "6")}):
    cell = [r for r in grid if (r[0], r[1]) == shape]
    chosen.append(min(cell, key=lambda r: float(r[4]))[3])
chosen += [rid for wave, _, rid in runs if wave in ("B", "C", "D")]
print(" ".join(dict.fromkeys(chosen)))
PY
)
  echo "evals: $ids"
  [ -n "$DRY" ] && return 0
  uv run projects/gpt/cli.py eval $(for r in $ids; do echo runs/gpt/$r; done) --batch-tokens 16384 > $LOGS/eval.log 2>&1 || echo "   evals failed, see $LOGS/eval.log"
}

case "$1" in
  all) waveA; waveB; waveC; waveD; waveE; evals ;;
  A) waveA ;;
  B) waveB ;;
  C) waveC ;;
  D) waveD ;;
  E) waveE ;;
  evals) evals ;;
  *) echo "usage: $0 all|A|B|C|D|E|evals"; exit 1 ;;
esac
