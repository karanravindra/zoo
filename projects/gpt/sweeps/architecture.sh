#!/usr/bin/env bash
# Synthetic profiler ablations. No GPU work or filesystem writes without --run.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash projects/gpt/sweeps/architecture.sh [--run] [OPTIONS]

Print commands by default; --run executes them on CUDA. Every selection includes
the baseline. Options may be combined; each cell changes only the listed feature
(apart from the deliberately combined fast path and multi-parameter features).
  --fast-norm --fast-doc-mask --fast-ema --fast-combined
  --mla --local --qk-norm --attn-gate --registers-prefix --registers-slots
  --value-residual --value-embeddings --ngram --smear --delta-net --batch
  --kernels   baseline plus each fast flag and their combination
  --all       all ordinary cells (excludes high-memory --mhc and --moe)
  --mhc --moe explicitly select high-memory L12 cells
  --large-batch  32768 global tokens, 8-sequence micro-batch (accumulation)
  --large-micro  32768 global tokens, 16-sequence micro-batch (high memory)
  --out DIR   new output directory (default <runs>/gpt/architecture-<time>)
  --help
Results are separate stdout files; the output directory must not already exist.
EOF
}

run=0
out=${ZOO_RUNS_ROOT:-runs}/gpt/architecture-$(date +%Y%m%d-%H%M%S)
declare -A selected=()
while (($#)); do
  case "$1" in
    --run) run=1 ;;
    --out) (($# >= 2)) || { echo "--out needs a directory" >&2; exit 2; }; out=$2; shift ;;
    --help) usage; exit 0 ;;
    --all) selected[all]=1 ;;
    --kernels) selected[fast-norm]=1; selected[fast-doc-mask]=1; selected[fast-ema]=1; selected[fast-combined]=1 ;;
    --fast-norm|--fast-doc-mask|--fast-ema|--fast-combined|--mla|--local|--qk-norm|--attn-gate|--registers-prefix|--registers-slots|--value-residual|--value-embeddings|--ngram|--smear|--delta-net|--mhc|--moe|--batch|--large-batch|--large-micro)
      selected["${1#--}"]=1 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if ((run)); then
  mkdir -- "$out" || { echo "Choose a new output directory: $out" >&2; exit 1; }
fi

cell() {
  local name=$1
  shift
  local -a cmd=(uv run --group gpt projects/gpt/cli.py profile --run "$@")
  printf '%q ' "${cmd[@]}"
  printf '> %q\n' "$out/$name.json"
  if ((run)); then
    ( set -o noclobber; "${cmd[@]}" > "$out/$name.json" )
  fi
}

enabled() { [[ ${selected[all]:-0} == 1 || ${selected[$1]:-0} == 1 ]]; }
cell baseline
if enabled fast-norm; then cell fast-norm --fast-norm; fi
if enabled fast-doc-mask; then cell fast-doc-mask --model.fast-doc-mask; fi
if enabled fast-ema; then cell fast-ema --model.fast-ema; fi
if enabled fast-combined; then cell fast-combined --fast-norm --model.fast-doc-mask --model.fast-ema; fi
if enabled mla; then cell mla --model.attention mla; fi
if enabled local; then cell local --model.global-layers 4,8,12; fi
if enabled qk-norm; then cell qk-norm --model.qk-norm; fi
if enabled attn-gate; then cell attn-gate --model.attn-gate; fi
if enabled registers-prefix; then cell registers-prefix --model.register-count 16; fi
if enabled registers-slots; then cell registers-slots --model.register-count 4 --model.register-every 128; fi
if enabled value-residual; then cell value-residual --model.value-residual; fi
if enabled value-embeddings; then cell value-embeddings --model.value-embeddings; fi
if enabled ngram; then cell ngram --model.ngram-order 2 --model.ngram-buckets 4096; fi
if enabled smear; then cell smear --model.smear; fi
if enabled delta-net; then cell delta-net --model.delta-net-layers 1,2,3,5,6,7,9,10,11; fi
if [[ ${selected[mhc]:-0} == 1 ]]; then cell mhc --model.mhc-streams 4 --model.mhc-iters 10; fi
if [[ ${selected[moe]:-0} == 1 ]]; then cell moe --model.moe-experts 8 --model.moe-top-k 3 --model.moe-shared 1; fi
if enabled batch; then cell batch-4 --model.batch-size 4; fi
if [[ ${selected[large-batch]:-0} == 1 ]]; then cell large-batch --model.global-batch 32768 --model.batch-size 8; fi
if [[ ${selected[large-micro]:-0} == 1 ]]; then cell large-micro --model.global-batch 32768 --model.batch-size 16; fi
