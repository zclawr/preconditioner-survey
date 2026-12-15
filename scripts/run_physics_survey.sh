#!/usr/bin/env bash
#
# Gather and cache survey results across the physics regimes of the Helmholtz,
# convection-diffusion, and Burgers operators, for every preconditioner at
# n = 32 with the GMRES, CG, and Chebyshev solvers.
#
# Usage (with the preconditioner-survey conda environment active):
#   scripts/run_physics_survey.sh          # launch in a detached tmux session
#   tmux attach -t pc-survey               # watch progress
#
# Environment overrides:
#   SESSION   tmux session name            (default: pc-survey)
#   PYTHON    python interpreter to use    (default: python on PATH)
#   N         grid size                    (default: 32)

set -uo pipefail

SESSION="${SESSION:-pc-survey}"
PYTHON="${PYTHON:-$(command -v python)}"

N="${N:-32}"
OPERATORS=(helmholtz convection_diffusion burgers)
SOLVERS=(gmres cg chebyshev)
PCS=(none jacobi sor ilu icc bjacobi asm gamg hypre)
# icc hangs indefinitely on the Burgers systems
PCS_BURGERS=(none jacobi sor ilu bjacobi asm gamg hypre)

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
SCRIPT="$PWD/scripts/run_physics_survey.sh"
LOG_DIR="logs/physics_survey"
SUMMARY="$LOG_DIR/summary.txt"

die() {
    echo "error: $*" >&2
    exit 1
}

if [ "${1:-}" = "--worker" ]; then
    mkdir -p "$LOG_DIR"
    : > "$SUMMARY"

    for op in "${OPERATORS[@]}"; do
        if [ "$op" = "burgers" ]; then
            pcs=("${PCS_BURGERS[@]}")
        else
            pcs=("${PCS[@]}")
        fi

        for solver in "${SOLVERS[@]}"; do
            log="$LOG_DIR/${op}_${solver}.log"
            echo "=== $(date '+%F %T')  operator=$op solver=$solver n=$N ==="
            if "$PYTHON" -u survey.py -op "$op" -n "$N" -s "$solver" -p "${pcs[@]}" 2>&1 | tee "$log"; then
                echo "SUCCESS $op $solver" >> "$SUMMARY"
            else
                echo "FAIL    $op $solver (exit $?, see $log)" >> "$SUMMARY"
            fi
        done
    done

    echo
    echo "===== $(date '+%F %T')  survey complete ====="
    cat "$SUMMARY"
    exit 0
fi

command -v tmux > /dev/null \
    || die "tmux is not installed."
"$PYTHON" -c "import petsc4py" 2> /dev/null \
    || die "'${PYTHON:-python}' cannot import petsc4py; activate the preconditioner-survey conda environment or set PYTHON."
! tmux has-session -t "=$SESSION" 2> /dev/null \
    || die "tmux session '$SESSION' already exists; attach with 'tmux attach -t $SESSION', or set SESSION to another name."

tmux new-session -d -s "$SESSION" env PYTHON="$PYTHON" N="$N" "$SCRIPT" --worker

echo "Launched survey in tmux session '$SESSION'."
echo " - attach:  tmux attach -t $SESSION"
echo " - logs:    $PWD/$LOG_DIR/<operator>_<solver>.log"
echo " - summary: $PWD/$SUMMARY (written as runs finish)"
echo " - cache:   $PWD/results/cache/<hash>.npy"
