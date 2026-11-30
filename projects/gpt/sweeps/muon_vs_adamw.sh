#!/bin/bash
# Muon vs AdamW for the 6-layer, 256-wide model (input projection, document mask, block 2048, sliding window 512 with layer 5
# global, batch 32,768 tokens, constant LR + EMA, warmup 200). W&B group "muon-vs-adamw".
#
#   projects/gpt/sweeps/muon_vs_adamw.sh grid      step 1: every learning rate on its own, 6e15 FLOPs (about 20 tokens per parameter)
#   projects/gpt/sweeps/muon_vs_adamw.sh extend    step 2: the best 2 runs per optimizer continue to 1.2e16, then 2.4e16 (about 40 and 80)
#   projects/gpt/sweeps/muon_vs_adamw.sh edges     which best values sit on the edge of their grid, and the runs that would add (runs nothing)
#   projects/gpt/sweeps/muon_vs_adamw.sh fill      run those extra runs (6e15, from scratch); repeat until `edges` says none
#   ONLY=muon-lr2e-3-adamlr2e-3 projects/gpt/sweeps/muon_vs_adamw.sh extend    redo one chain (e.g. after a W&B hiccup)
#   DRY=1 projects/gpt/sweeps/muon_vs_adamw.sh grid      print the commands, run nothing
#
# AdamW trains every parameter. Muon trains the 2D matrices inside the transformer blocks; the embedding, the input projection
# and the norms stay on AdamW (--lr). Muon's LR (--muon-lr) is in AdamW units (torch's match_rms_adamw scaling).
#   AdamW   lr in 0.5, 1, 2, 4, 8 e-3                                      (5 runs)
#   Muon    muon-lr in 0.5, 1, 2, 4 e-3  x  AdamW-group lr in 1, 2, 4 e-3  (12 runs)
# A run to a larger budget resumes the smaller one's last checkpoint (constant LR, so it passes through it).

cd "$(dirname "$0")/../../.." || exit 1

CORPUS=.builds/tmp2lpcg7nr   # the 1B-token build: 2.4e16 FLOPs is about 0.48B tokens
LOGS=/tmp/gpt-muon-vs-adamw
RESULTS=$LOGS/grid.tsv       # optimizer, LR, Muon LR, run id, val/bpb of the 6e15 run (written by `grid`, read by `extend`)
mkdir -p $LOGS

# train NAME BUDGET [--flags...] [-- PARENT_RUN_ID]  ->  sets RUN_ID to the new run's id
train() {
  name=$1; budget=$2; shift 2
  flags=(); parent=""
  while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then parent=$2; break; fi
    flags+=("$1"); shift
  done
  echo "== $name ${parent:+(resumes $parent)}"

  command=(uv run projects/gpt/cli.py pretrain
    --name "$name" --group muon-vs-adamw --dataset fineweb-edu-4k
    --input-proj --doc-mask --global-layers 5
    --block-size 2048 --max-flops "$budget" --global-batch 32768 --micro-tokens 65536
    --corpus-build "$CORPUS" "${flags[@]}")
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

record() {  # record OPTIMIZER LR MUON_LR  (after a `train`)
  [ -n "$DRY" ] && return 0
  printf "%s\t%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$RUN_ID" "$(final_bpb "$RUN_ID")" >> $RESULTS
}

grid() {
  : > $RESULTS
  for lr in 0.5e-3 1e-3 2e-3 4e-3 8e-3; do
    train "adamw-lr$lr-flops6e15" 6e15 --optimizer adamw --lr $lr && record adamw $lr -
  done
  for muon_lr in 0.5e-3 1e-3 2e-3 4e-3; do
    for lr in 1e-3 2e-3 4e-3; do
      train "muon-lr$muon_lr-adamlr$lr-flops6e15" 6e15 --optimizer muon --muon-lr $muon_lr --lr $lr && record muon $lr $muon_lr
    done
  done
  echo "Grid done; best first:"; sort -t$'\t' -k5 -g $RESULTS
}

# The runs that would move each best value off the edge of its grid, as "OPTIMIZER LR MUON_LR" lines (stdout) and a note per
# edge (stderr). A best at the lowest or highest value of an axis gets one new point beyond it (half or double), with the other
# settings at the best's: a line through the optimum, not a whole new row of the grid.
missing() {
  python3 - $RESULTS <<'PY'
import csv, sys
rows = [(o, float(lr), None if m == "-" else float(m), float(b)) for o, lr, m, _, b in csv.reader(open(sys.argv[1]), delimiter="\t")]
done = {(o, lr, m) for o, lr, m, _ in rows}
for opt in ("adamw", "muon"):
    mine = [r for r in rows if r[0] == opt]
    if not mine:
        continue
    _, lr, m, bpb = min(mine, key=lambda r: r[3])
    axes = {"lr": (lr, sorted({r[1] for r in mine}))}
    if opt == "muon":
        axes["muon-lr"] = (m, sorted({r[2] for r in mine}))
    for axis, (best, values) in axes.items():
        for edge, factor in ((values[0], 0.5), (values[-1], 2)):
            if best != edge:
                continue
            new = {"lr": (best * factor if axis == "lr" else lr), "muon-lr": (best * factor if axis == "muon-lr" else m)}
            point = (opt, new["lr"], new["muon-lr"])
            print(f"{opt}: best {bpb:.4f} has {axis} {best:g} at the {'low' if factor < 1 else 'high'} edge of {[f'{v:g}' for v in values]}", file=sys.stderr)
            if point not in done:
                print(opt, f"{new['lr']:g}", "-" if new["muon-lr"] is None else f"{new['muon-lr']:g}")
PY
}

edges() {
  runs=$(missing) || return 1
  [ -z "$runs" ] && { echo "No best value is on the edge of its grid."; return 0; }
  echo "Extra runs (6e15 each):"; echo "$runs"
}

fill() {
  missing | while read -r optimizer lr muon_lr; do
    if [ "$optimizer" = adamw ]; then
      train "adamw-lr$lr-flops6e15" 6e15 --optimizer adamw --lr "$lr" && record adamw "$lr" -
    else
      train "muon-lr$muon_lr-adamlr$lr-flops6e15" 6e15 --optimizer muon --muon-lr "$muon_lr" --lr "$lr" && record muon "$lr" "$muon_lr"
    fi
  done
  edges
}

extend() {
  for optimizer in adamw muon; do
    # the 2 lowest val/bpb of this optimizer
    grep -P "^$optimizer\t" $RESULTS | sort -t$'\t' -k5 -g | head -2 | while IFS=$'\t' read -r _ lr muon_lr parent _; do
      flags=(--optimizer $optimizer --lr $lr); [ "$optimizer" = muon ] && flags+=(--muon-lr $muon_lr)
      tag="$optimizer-lr$lr"; [ "$optimizer" = muon ] && tag="muon-lr$muon_lr-adamlr$lr"
      [ -n "$ONLY" ] && [ "$tag" != "$ONLY" ] && continue
      train "$tag-flops1.2e16" 1.2e16 "${flags[@]}" -- "$parent" || continue
      train "$tag-flops2.4e16" 2.4e16 "${flags[@]}" -- "$RUN_ID"
    done
  done
}

case "$1" in
  grid) grid ;;
  edges) edges ;;
  fill) fill ;;
  extend) extend ;;
  *) echo "usage: $0 grid|edges|fill|extend"; exit 1 ;;
esac
