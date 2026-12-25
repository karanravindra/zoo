# Shared by the sweeps (`. "$(dirname "$0")/common.sh"`, run from the repo root).
#
# Every finished run is scored on the quick evaluation suite (`cli.py eval --quick`: about a minute, saved in <run>/eval/, not logged to
# W&B). EVAL=core selects the eight standard benchmarks, EVAL=full the full suite (both logged to W&B).
# EVAL=off skips evaluation. DRY=1 prints the commands.
EVAL=${EVAL:-quick}
RUNS=${ZOO_RUNS_ROOT:-runs}/gpt

# the newest run folder whose config.json carries this name
run_dir() {
    python3 - "$RUNS" "$1" <<'PY'
import glob, json, os, sys
hits = [d for d in glob.glob(sys.argv[1] + "/*/") if os.path.exists(d + "config.json") and json.load(open(d + "config.json"))["config"].get("name") == sys.argv[2]]
print(max(hits, key=os.path.getmtime).rstrip("/") if hits else "")
PY
}

# evaluate NAME: scores the run of that name. A failed evaluation is reported and the sweep goes on.
evaluate() {
    local args
    case "$EVAL" in
        off) return ;;
        quick) args="--quick" ;;
        core) args="--tasks core --skip-saved" ;;
        full) args="" ;;
        *) echo "EVAL must be quick, core, full or off, not $EVAL" >&2; return ;;
    esac
    if [ -n "$DRY" ]; then
        echo "uv run projects/gpt/cli.py eval <run folder of $1> $args"
        return
    fi
    local dir
    dir=$(run_dir "$1")
    if [ -z "$dir" ]; then
        echo "FAILED: no run named $1 to evaluate" >&2
        return
    fi
    uv run projects/gpt/cli.py eval "$dir" $args || echo "FAILED: the evaluation of $1" >&2
}
