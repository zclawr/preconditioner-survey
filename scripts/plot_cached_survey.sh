#!/usr/bin/env bash
# Plot the surveys cached by run_physics_survey.sh, in a detached tmux session.
#
#   scripts/plot_cached_survey.sh       # launch (preconditioner-survey env active)
#   tmux attach -t pc-plots             # watch
#
# Figures: results/figures/<solver>/<kind>/<operator>/n_<N>/
#          results/figures/<solver>/category_heatmap.png   (all operators)
# Logs:    logs/cached_plots/, with one SUCCESS/FAIL line per run in summary.txt
#
# Environment overrides: N (grid size), PYTHON, OBSERVERS

set -o pipefail

N="${N:-32}"
PYTHON="${PYTHON:-$(command -v python)}"
OBSERVERS="${OBSERVERS:-eigenspectrum solver_residuals solver_its solve_wallclock parametric_spectrum}"
OPERATORS=(helmholtz convection_diffusion burgers)
SOLVERS=(gmres cg chebyshev)
PCS=(none jacobi sor ilu icc bjacobi asm gamg hypre)
PCS_BURGERS=(none jacobi sor ilu bjacobi asm gamg hypre)   # cached without icc
FIGURES=results/figures
LOGS=logs/cached_plots

cd "$(dirname "$0")/.." || exit 1

if [ "${1:-}" != "--worker" ]; then
    tmux new-session -d -s pc-plots -c "$PWD" \
        env N="$N" PYTHON="$PYTHON" OBSERVERS="$OBSERVERS" scripts/plot_cached_survey.sh --worker \
        && echo "Plotting in tmux session 'pc-plots'; progress in $LOGS/summary.txt"
    exit
fi

export MPLBACKEND=Agg
mkdir -p "$LOGS"
: > "$LOGS/summary.txt"

# Run a command, log it to $LOGS/<name>.log, record whether it succeeded.
run() {
    local name="$1"; shift
    echo "=== $name (n=$N) ==="
    if "$@" 2>&1 | tee "$LOGS/$name.log"; then
        echo "SUCCESS $name" >> "$LOGS/summary.txt"
    else
        echo "FAIL    $name" >> "$LOGS/summary.txt"
    fi
}

for op in "${OPERATORS[@]}"; do
    pcs=("${PCS[@]}")
    [ "$op" = burgers ] && pcs=("${PCS_BURGERS[@]}")

    for solver in "${SOLVERS[@]}"; do
        run "${op}_${solver}" "$PYTHON" -u survey.py -op "$op" -n "$N" -s "$solver" \
            -p "${pcs[@]}" -ob $OBSERVERS --plot

        # survey.py writes to <kind>/<operator>; file that under the solver.
        for src in "$FIGURES"/*/"$op"; do
            [ -d "$src" ] || continue
            dst="$FIGURES/$solver/$(basename "$(dirname "$src")")"
            mkdir -p "$dst"
            rm -rf "$dst/$op"
            mv "$src" "$dst/"
            rmdir "$(dirname "$src")" 2> /dev/null
        done
    done
done

# One heatmap per solver across all operators
run category_heatmap "$PYTHON" -u -m visualizations.clustering -n "$N" -s "${SOLVERS[@]}" -O "$FIGURES"

cat "$LOGS/summary.txt"
