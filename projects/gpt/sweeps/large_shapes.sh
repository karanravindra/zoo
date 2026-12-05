#!/bin/bash
# Depth vs width at 60M, 90M and 120M parameters (SmolLM-135M's size) for Muon, 10 tokens per parameter, block 2048, input projection,
# document mask, sliding window 512 with the second-to-last layer global, constant LR + EMA, warmup 200, batch 32,768, the default SwiGLU
# ratio. W&B group "large-shapes".
#
#   projects/gpt/sweeps/large_shapes.sh probe      throughput and the micro-batch that fits, per shape (about 40 minutes)
#   projects/gpt/sweeps/large_shapes.sh lr         Muon LR bracket at 12 x 640 (3 runs, 1e17 FLOPs each)
#   projects/gpt/sweeps/large_shapes.sh ladder     the four 60M shapes, 10 tokens/param
#   projects/gpt/sweeps/large_shapes.sh confirm    12 x 768 (89M), 10 tokens/param
#   projects/gpt/sweeps/large_shapes.sh big        the 120M shapes (30 x 576 is SmolLM-135M's; BIG="30,576 17,768" overrides the list)
#   projects/gpt/sweeps/large_shapes.sh followup   24 x 448 LR check, 12 x 768 on to 1e18, 14 x 832, then their evals (about 7.5 hours)
#   projects/gpt/sweeps/large_shapes.sh final     the base model: 14 x 832 (121M) continued from its 10 tokens/param run to 40 tokens/param (3.9e18 FLOPs), then its evals
#   projects/gpt/sweeps/large_shapes.sh decay     a decayed copy of that base model: from its last checkpoint, 10% more steps (COOLDOWN=0.1) with the LR falling linearly to zero, then its evals
#   MIX_BUILD=.builds/<name> projects/gpt/sweeps/large_shapes.sh wiki    the `decay` run again, on the FineWeb-Edu base + Wikipedia (`cli.py mix`) so that 20% of its windows are Wikipedia, then its evals
#   projects/gpt/sweeps/large_shapes.sh evals      the loss sets, blimp and the rest on every run of the sweep but the LR bracket's losers
#   DRY=1 projects/gpt/sweeps/large_shapes.sh all  print the commands, run nothing  (all = lr ladder confirm big evals; run probe first)
#
# LR of a shape: the bracket's best at 12 x 640 x (640 / dim)^1.5 x 0.85^(log2(layers / 12)). Each doubling of the width cost a factor 2.8 in
# the best Muon LR at 6 layers (256 -> 512), each doubling of the depth about 0.85 (384, 512); the rule is a guess beyond 512 wide.
# The 12 x 640 ladder run resumes the bracket's best run (a constant LR: the run passes through the smaller budget), so it costs 1.7e17.
# The AdamW group (embedding, input projection, norms) is at 4e-3 x 256 / dim. The micro-batch of a shape comes from `probe`.

cd "$(dirname "$0")/../../.." || exit 1

CORPUS=.builds/tmp1t0hnt13   # the 3B-token build (the largest run here is 1.3B tokens)
GROUP=large-shapes
LOGS=${LOGS:-/tmp/gpt-large-shapes}
PROBE=$LOGS/probe.tsv        # LAYERS, DIM, largest micro-batch tokens that fit, micro-batch tokens used (half of it), steps/s, TFLOP/s, hours per 1e17 FLOPs
GRID=$LOGS/grid.tsv          # DIM, LAYERS, MUON LR, run id, val/bpb: the LR bracket
RUNS=$LOGS/runs.tsv          # STAGE, name, run id: every run of the sweep, for the evals
mkdir -p $LOGS

# fpt LAYERS DIM: FLOPs per training token; params LAYERS DIM; flops LAYERS DIM TOKENS_PER_PARAM
shape_info() {
  uv run python - "$@" <<'PY'
import sys
sys.path.insert(0, "projects/gpt")
from config import Config
what, layers, dim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
c = Config(vocab_size=4096, block_size=2048, input_proj=True, doc_mask=True, global_layers=str(layers - 1), window=512, dim=dim, n_layers=layers)
if what == "fpt":
    print(c.train_flops_per_token)
elif what == "flops":
    print(f"{float(sys.argv[4]) * c.n_params * c.train_flops_per_token:.3g}")
PY
}

micro_for() {   # the micro-batch tokens the probe chose for a shape (65536 = no accumulation, when nothing was probed)
  awk -F'\t' -v l="$1" -v d="$2" '$1 == l && $2 == d {print $4; found = 1} END {if (!found) print 65536}' $PROBE 2>/dev/null || echo 65536
}

# run_cmd NAME LOG ARGS...: pretrain with the common flags
pretrain() {
  name=$1; shift
  command=(uv run projects/gpt/cli.py pretrain --name "$name" --dataset "${DATASET:-fineweb-edu-4k}" --corpus-build "$CORPUS"
    --input-proj --doc-mask --block-size 2048 --global-batch 32768 --optimizer muon "$@")
}

# probe_one LAYERS DIM MICRO STEPS: a short throwaway run (no W&B) writing its metrics under /mnt/ai/zoo/probe-runs; prints the median steps/s, or nothing if it failed
probe_one() {
  layers=$1; dim=$2; micro=$3; steps=$4
  adam_lr=$(python3 -c "print(f'{4e-3 * 256 / $dim:.2g}')")
  flops=$(python3 -c "print($steps * 32768 * $(shape_info fpt "$layers" "$dim"))")
  rm -rf /mnt/ai/zoo/probe-runs; mkdir -p /mnt/ai/zoo/probe-runs
  pretrain "probe-d$dim-L$layers" --group probe --wandb disabled --n-layers "$layers" --dim "$dim" --global-layers "$((layers - 1))" \
    --muon-lr 0.5e-3 --lr "$adam_lr" --micro-tokens "$micro" --val-every "$steps" --val-tokens 262144 --max-flops "$flops" --log-every 20
  ZOO_RUNS_ROOT=/mnt/ai/zoo/probe-runs "${command[@]}" < /dev/null > $LOGS/probe-d$dim-L$layers-$micro.log 2>&1 || return 1
  python3 - <<'PY'
import csv, glob, statistics
rows = [r for f in glob.glob("/mnt/ai/zoo/probe-runs/gpt/*/csv/metrics.csv") for r in csv.DictReader(open(f)) if r.get("perf/steps_per_s")]
v = [float(r["perf/steps_per_s"]) for r in rows][1:]   # the first reading includes the compile
print(statistics.median(v) if v else "")
PY
}

probe() {
  : > $PROBE.new
  for shape in "8 384" "6 512" "24 448" "18 512" "12 640" "8 768" "12 768" "30 576" "17 768" "20 704" "14 832"; do
    set -- $shape; layers=$1; dim=$2
    fit=""
    for micro in 32768 16384 8192 4096 2048; do   # the largest micro-batch that runs (no OOM) for 40 steps
      if [ -n "$DRY" ]; then echo "probe $layers x $dim at $micro tokens"; fit=$micro; break; fi
      if [ -n "$(probe_one "$layers" "$dim" "$micro" 40)" ]; then fit=$micro; break; fi
    done
    [ -n "$fit" ] || { echo "d$dim L$layers: does not fit even at 2048 tokens"; continue; }
    use=$((fit / 2)); [ $use -lt 2048 ] && use=2048   # headroom for the other GPU users
    [ -n "$DRY" ] && continue
    sps=$(probe_one "$layers" "$dim" "$use" 300)
    python3 - "$layers" "$dim" "$fit" "$use" "${sps:-0}" "$(shape_info fpt "$layers" "$dim")" >> $PROBE.new <<'PY'
import sys
layers, dim, fit, use, sps, fpt = sys.argv[1:]
sps, fpt = float(sps), float(fpt)
flops_s = sps * 32768 * fpt
print(f"{layers}\t{dim}\t{fit}\t{use}\t{sps:.2f}\t{flops_s / 1e12:.1f}\t{1e17 / flops_s / 3600 if flops_s else 0:.2f}")
PY
    tail -1 $PROBE.new
  done
  [ -n "$DRY" ] || { mv $PROBE.new $PROBE; rm -rf /mnt/ai/zoo/probe-runs; }
}

final_bpb() {
  python3 - "$1" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(f"runs/gpt/{sys.argv[1]}/csv/metrics.csv")) if r.get("val/bpb")]
print(rows[-1]["val/bpb"])
PY
}

# train STAGE LAYERS DIM MUON_LR FLOPS [RESUME_RUN_ID]  ->  sets RUN_ID   (SUFFIX, if set, is appended to the run name)
train() {
  stage=$1; layers=$2; dim=$3; muon_lr=$4; flops=$5; resume=$6
  adam_lr=$(python3 -c "print(f'{4e-3 * 256 / $dim:.2g}')")
  name="d$dim-L$layers-muon-lr$muon_lr$SUFFIX"
  echo "== $name"
  extra=(); [ -n "$resume" ] && extra=(--resume "runs/gpt/$resume/checkpoints/last.ckpt")
  extra+=("${TRAIN_ARGS[@]}")   # more flags for the run (decay below sets --cooldown)
  pretrain "$name" --group $GROUP --n-layers "$layers" --dim "$dim" --global-layers "$((layers - 1))" \
    --muon-lr "$muon_lr" --lr "$adam_lr" --micro-tokens "${MICRO:-$(micro_for "$layers" "$dim")}" --max-flops "$flops" "${extra[@]}"
  if [ -n "$DRY" ]; then echo "${command[@]}"; RUN_ID=dry-run; return 0; fi
  "${command[@]}" < /dev/null > "$LOGS/$name.log" 2>&1 || { echo "   failed, see $LOGS/$name.log"; return 1; }
  RUN_ID=$(grep -m1 -oP '^Run \K[0-9a-f]{8}' "$LOGS/$name.log")
  printf "%s\t%s\t%s\n" "$stage" "$name" "$RUN_ID" >> $RUNS
}

# best_lr: the Muon LR at the minimum of a parabola through the three bracket points (log2 of the LR), or the lowest run's LR on an edge
best_lr() {
  python3 - "$GRID" <<'PY'
import csv, math, sys
rows = sorted((float(lr), float(b)) for d, l, lr, _, b in csv.reader(open(sys.argv[1]), delimiter="\t"))
i = min(range(len(rows)), key=lambda k: rows[k][1])
lr = rows[i][0]
if 0 < i < len(rows) - 1:
    (x0, y0), (x1, y1), (x2, y2) = [(math.log2(a), b) for a, b in rows[i - 1 : i + 2]]
    if y0 - 2 * y1 + y2 > 0:
        x = x1 + 0.5 * (x1 - x0) * (y0 - y2) / (y0 - 2 * y1 + y2)
        lr = 2 ** min(max(x, x0), x2)
print(f"{lr:.2g}")
PY
}

lr_for() {   # LAYERS DIM
  python3 -c "import math; print(f'{$(best_lr) * (640 / $2) ** 1.5 * 0.85 ** math.log2($1 / 12):.2g}')"
}

lr() {
  for muon_lr in 0.35e-3 0.5e-3 0.7e-3; do
    train lr 12 640 $muon_lr 1e17 || continue   # about 3.7 tokens/param
    [ -n "$DRY" ] || printf "640\t12\t%s\t%s\t%s\n" "$muon_lr" "$RUN_ID" "$(final_bpb "$RUN_ID")" >> $GRID
  done
}

ladder() {
  best=$(best_lr); best_id=$(awk -F'\t' -v b="$best" 'BEGIN{m=1e9} {d=($3>b?$3-b:b-$3); if (d<m) {m=d; id=$4}} END{print id}' $GRID 2>/dev/null)
  echo "bracket best $best (run ${best_id:-none})"
  train ladder 12 640 "$best" "$(shape_info flops 12 640 10)" "$best_id"      # continues the bracket's nearest run, so it is the whole 10 tokens/param
  for shape in "18 512" "8 768" "24 448"; do
    set -- $shape
    train ladder "$1" "$2" "$(lr_for "$1" "$2")" "$(shape_info flops "$1" "$2" 10)"
  done
}

confirm() { train confirm 12 768 "$(lr_for 12 768)" "$(shape_info flops 12 768 10)"; }

big() {
  for shape in ${BIG:-30,576 17,768}; do
    layers=${shape%,*}; dim=${shape#*,}
    train big "$layers" "$dim" "$(lr_for "$layers" "$dim")" "$(shape_info flops "$layers" "$dim" 10)"
  done
}

evals() {
  ids=$(awk -F'\t' '$1 != "lr" {print $3}' $RUNS | tr '\n' ' ')
  echo "evals: $ids"
  [ -n "$DRY" ] && return 0
  uv run projects/gpt/cli.py eval $(for r in $ids; do echo runs/gpt/$r; done) --batch-tokens 16384 > $LOGS/eval.log 2>&1 || echo "   evals failed, see $LOGS/eval.log"
}

# The follow-up to the shape ladder: the LR the deep shapes were given (24 x 448 at two other LRs, against the ladder run's curve at the same
# FLOPs), 12 x 768 continued to 1e18 (its checkpoint at 5.3e17: a constant LR, so the same run on), and 14 x 832 (aspect 59) at 10 tokens/param.
followup() {
  SUFFIX=-lrcheck train lrcheck 24 448 0.6e-3 1e17
  SUFFIX=-lrcheck train lrcheck 24 448 1.4e-3 1e17
  SUFFIX=-to1e18 train extend 12 768 "$(lr_for 12 768)" 1.0e18 6955a8e6   # the confirm run, which was at 0.53e-3: model and optimizer flags must match it
  train wide 14 832 "$(lr_for 14 832)" "$(shape_info flops 14 832 10)"
  ids=$(awk -F'\t' '$1 == "extend" || $1 == "wide" {print $3}' $RUNS | tr '\n' ' ')
  echo "evals: $ids"
  [ -n "$DRY" ] && return 0
  uv run projects/gpt/cli.py eval $(for r in $ids; do echo runs/gpt/$r; done) --batch-tokens 16384 > $LOGS/eval-followup.log 2>&1 || echo "   evals failed, see $LOGS/eval-followup.log"
}

# The base model: 14 x 832 (the "wide" run 0637e26c, 1.2B tokens: 0.002 bpb better than 17 x 768 at every FLOP budget, 9% faster per step) continued to
# 40 tokens/param on the 13.3B-token build (it starts with the 3B build the run used, so the resume keeps the data order and sees no window twice). The same
# constant LR and EMA, so every smaller budget is a point on its curve. FINAL_LAYERS, FINAL_DIM, FINAL_LR and FINAL_BASE (the run to continue) pick another shape.
FINAL_LAYERS=${FINAL_LAYERS:-14}; FINAL_DIM=${FINAL_DIM:-832}; FINAL_LR=${FINAL_LR:-0.00046}; FINAL_BASE=${FINAL_BASE:-0637e26c}
final() {
  CORPUS=.builds/tmp7jiof76x GROUP=final SUFFIX=-to4e18 train final "$FINAL_LAYERS" "$FINAL_DIM" "$FINAL_LR" "$(shape_info flops "$FINAL_LAYERS" "$FINAL_DIM" 40)" "$FINAL_BASE" || return 1
  echo "evals: $RUN_ID"
  [ -n "$DRY" ] && return 0
  uv run projects/gpt/cli.py eval runs/gpt/$RUN_ID --batch-tokens 16384 > $LOGS/eval-final.log 2>&1 || echo "   evals failed, see $LOGS/eval-final.log"
}

# A decayed copy of the base model: the final run's last checkpoint (constant LR, so the same run on) continued for COOLDOWN x its steps with the LR falling
# linearly from the peak to zero (--cooldown). The base model's own checkpoint is untouched, so both stay: the constant-LR one can be extended, this one is the
# best final loss for that many tokens. FINAL_ID overrides the base run (default: the last "final" run in runs.tsv).
decay() {
  id=${FINAL_ID:-$(awk -F'\t' '$1 == "final" {print $3}' $RUNS | tail -1)}
  [ -n "$id" ] || { echo "no final run in $RUNS: pass FINAL_ID"; return 1; }
  fpt=$(shape_info fpt "$FINAL_LAYERS" "$FINAL_DIM")
  read -r cool flops < <(uv run python - "runs/gpt/$id/checkpoints/last.ckpt" "${COOLDOWN:-0.1}" "$fpt" <<'PY'
import sys, torch
ckpt, frac, fpt = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
done = torch.load(ckpt, map_location="cpu", weights_only=False)["global_step"]
cool = round(done * frac / 250) * 250   # a multiple of val_every, like every budget
print(cool, f"{(done + cool + 0.5) * fpt * 32768:.10g}")   # + half a step: the budget rounds down to whole steps
PY
)
  echo "base run $id: $cool decay steps, max_flops $flops"
  TRAIN_ARGS=(--cooldown "$cool")   # an array cannot be a one-command prefix assignment
  CORPUS=${CORPUS:-.builds/tmp7jiof76x} GROUP=final SUFFIX=${SUFFIX:--decay} train decay "$FINAL_LAYERS" "$FINAL_DIM" "$FINAL_LR" "$flops" "$id" || return 1
  echo "evals: $RUN_ID"
  [ -n "$DRY" ] && return 0
  uv run projects/gpt/cli.py eval runs/gpt/$RUN_ID --batch-tokens 16384 > $LOGS/eval-${SUFFIX#-}.log 2>&1 || echo "   evals failed, see $LOGS/eval-${SUFFIX#-}.log"
}

# The `decay` run again (the same checkpoint, the same 14,750 steps, the same schedule), but on the corpus `cli.py mix` wrote: the whole FineWeb-Edu base followed by English Wikipedia
# without WikiText-103's validation and test articles, sized so that Wikipedia is 20% of the windows the final run had not seen. The resumed run skips what the checkpoint
# consumed and draws the decay's windows from the rest, so everything it trains on is new and about 20% of it is Wikipedia. `decay` is its control.
wiki() {
  [ -n "$MIX_BUILD" ] || { echo "pass MIX_BUILD=.builds/<name> (the build that cli.py mix printed)"; return 1; }
  DATASET=fineweb-edu-wiki-4k CORPUS=$MIX_BUILD SUFFIX=-decay-wiki20 decay
}

case "$1" in
  all) lr; ladder; confirm; big; evals ;;
  probe) probe ;;
  lr) lr ;;
  ladder) ladder ;;
  confirm) confirm ;;
  big) big ;;
  evals) evals ;;
  followup) followup ;;
  final) final ;;
  decay) decay ;;
  wiki) wiki ;;
  *) echo "usage: $0 probe|lr|ladder|confirm|big|evals|followup|final|decay|wiki|all"; exit 1 ;;
esac
