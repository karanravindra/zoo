#!/usr/bin/env bash
# Runs the tests: the zoo library's (tests/) and each project's (every projects/<name>/ with a tests/ folder, found here, so a new
# project is picked up). Projects share test file names, so each runs in its own pytest process, from its own directory, in parallel.
#
#   ./test.sh            everything
#   ./test.sh gpt dit    only these (`zoo` = the library)
#
# pytest flags go in PYTEST_ADDOPTS, e.g. PYTEST_ADDOPTS="-x -k ema" ./test.sh zoo
#
# A test run never changes the environment (`uv run --no-sync`): install every dependency group once with `uv sync --all-groups`.
# Unless they are set already, W&B is disabled and ZOO_RUNS_ROOT points at a temp dir, so tests never touch real runs.
set -uo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
cd "$root" || exit 2

has_tests() { [ "$1" = zoo ] && [ -d tests ] || [ -d "projects/$1/tests" ]; }

# Does pyproject.toml define a dependency group of this name?
has_group() {
    awk -v name="$1" '/^\[/ { inside = ($0 == "[dependency-groups]") } inside && $1 == name && $2 == "=" { found = 1 } END { exit !found }' pyproject.toml
}

targets=()
if [ $# -eq 0 ]; then
    targets=(zoo)
    for dir in projects/*/tests; do
        [ -d "$dir" ] && targets+=("$(basename "$(dirname "$dir")")")
    done
else
    for name in "$@"; do
        if ! has_tests "$name"; then
            echo "test.sh: no tests for '$name' (expected zoo, or a projects/<name>/ with a tests/ folder)" >&2
            exit 2
        fi
        targets+=("$name")
    done
fi

if ! uv run --no-sync python -c "import pytest, zoo" >/dev/null 2>&1; then
    echo "test.sh: the environment is missing pytest or zoo; run \`uv sync --all-groups\` first" >&2
    exit 2
fi

tmp="$(mktemp -d)"
pids=()
trap 'rm -rf "$tmp"' EXIT
# background jobs of a script ignore Ctrl-C, so pass it on
trap '[ ${#pids[@]} -gt 0 ] && kill "${pids[@]}" 2>/dev/null; exit 130' INT TERM

export ZOO_RUNS_ROOT="${ZOO_RUNS_ROOT:-$tmp/runs}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
# share the cores: parallel torch processes that each take all of them slow each other down badly
cores="$(getconf _NPROCESSORS_ONLN)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$((cores > ${#targets[@]} ? cores / ${#targets[@]} : 1))}"

for name in "${targets[@]}"; do
    dir="projects/$name"
    group=()
    if [ "$name" = zoo ]; then
        dir="."
    elif has_group "$name"; then
        group=(--group "$name")
    fi
    (
        SECONDS=0
        cd "$dir" || exit 2
        uv run --no-sync ${group[@]+"${group[@]}"} pytest -q tests >"$tmp/$name.log" 2>&1
        status=$?
        echo "$SECONDS" >"$tmp/$name.seconds"
        exit $status
    ) &
    pids+=($!)
done

summary=()
failed=0
for i in "${!targets[@]}"; do
    name="${targets[$i]}"
    wait "${pids[$i]}"
    status=$?
    result=PASS
    if [ $status -ne 0 ]; then  # includes 5, "no tests collected": a tests/ folder that runs nothing is broken
        result=FAIL
        failed=1
        printf '\n===== %s (exit %d) =====\n' "$name" "$status"
        cat "$tmp/$name.log"
    fi
    counts="$(tail -n 1 "$tmp/$name.log" | tr -d '=' | sed -e 's/^ *//' -e 's/ *$//')"
    summary+=("$(printf '%s  %-14s %4ss  %s' "$result" "$name" "$(cat "$tmp/$name.seconds" 2>/dev/null)" "$counts")")
done

echo
printf '%s\n' "${summary[@]}"
exit $failed
