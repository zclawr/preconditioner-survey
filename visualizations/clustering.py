"""Survey observer that groups results by PDE category.

One observer, registered in survey.py's `survey_observer_map`. Unlike the per-system
observers, it is called once per grid size with every system of the survey, as
`observer(op, pcs, n, params_set, results)` with `results` indexed by (params, pc):

    plot_category_clusters   category_heatmap: iterations of every preconditioner on every
                             system, systems grouped into elliptic / parabolic / hyperbolic

Like spectral.py, this module does not import survey.py, so survey.py can import it.
survey.py passes the solver name and iteration limit through `util.configure` before plotting.
Figures go to results/figures/clustering/<operator>/n_<n>/.

Definitions
-----------
category        Helmholtz and Poisson are elliptic and heat is parabolic. Convection-
                diffusion is elliptic, and Burgers parabolic, until the cell Peclet or
                cell Reynolds number exceeds one; beyond that the first-order terms
                dominate at the grid scale and the system is labelled hyperbolic.
performance     Iteration count. A solve that did not converge is a failure and is
                drawn at the iteration limit.

Standalone use
--------------
A survey covers one operator, so the observer compares the regimes of a single operator.
To compare across operators, run this module from the repository root; it reads several
cached surveys and draws the same figure over all of their systems, per solver:

    python -m visualizations.clustering                      # every cached operator and solver
    python -m visualizations.clustering -s gmres -op helmholtz convection_diffusion

Suggested edits to other files
------------------------------
None is required.

1. survey.py, `-O/--outdir` is parsed but unused, so the observer writes under the fixed
   results/figures like the existing ones. If it is wired up, pass it to
   `util.configure(outdir=...)`, which `util.observer_outdir` already honors.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch

from paths import CLUSTERING_PATH
from style import IEEE_PAGE_WIDTH, OKABE_ITO, STYLE
from util import (DEFAULT_MAX_IT, OPERATOR_LABELS, cached_survey_parser, describe, load_cached_survey,
                  observer_outdir, save_figure, solver_label, survey_setting)

CATEGORIES = ["elliptic", "parabolic", "hyperbolic"]
CATEGORY_COLORS = dict(zip(CATEGORIES, [OKABE_ITO[1], OKABE_ITO[3], OKABE_ITO[2]]))

FAILED_COLOR = OKABE_ITO[2]
NOT_RUN_COLOR = "#DDDDDD"

# max |u^0| of the initial state in operators/burgers.py, sin(2 pi x) + sin(2 pi y).
BURGERS_MAX_SPEED = 2.0

# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------

def categorize(operator, n, params):
    """Assign a system to elliptic, parabolic, or hyperbolic by its regime."""
    if operator in ("poisson", "helmholtz"):
        return "elliptic"
    if operator == "heat":
        return "parabolic"
    if operator == "convection_diffusion":
        # |beta| h / (2 eps) with |beta| = 1 and h = 1 / (n + 1).
        cell_peclet = params["peclet"] / (2.0 * (n + 1))
        return "hyperbolic" if cell_peclet > 1.0 else "elliptic"
    if operator == "burgers":
        # max|u^0| h / (2 eps) with h = 1 / n.
        cell_reynolds = params["reynolds"] * BURGERS_MAX_SPEED / (2.0 * n)
        return "hyperbolic" if cell_reynolds > 1.0 else "parabolic"
    raise ValueError(f"No category rule for operator '{operator}'.")

def make_system(operator, n, params, results):
    """One linear system: its labels and results keyed by preconditioner."""
    return {
        "operator": operator,
        "n": n,
        "params": params,
        "category": categorize(operator, n, params),
        "results": results,
    }

# ---------------------------------------------------------------------------
# Loading cached surveys
# ---------------------------------------------------------------------------

def load_systems(solver, args):
    """Every system of the cached surveys of `solver`, for standalone use."""
    systems = []
    for operator in args.operators:
        history, pcs, params_set = load_cached_survey(operator, solver, args)
        if history is not None:
            systems += survey_systems(operator, pcs, args.n, params_set, history[0])
    return systems

def survey_pcs(systems, pcs):
    """The preconditioners of `pcs` that were run on at least one system."""
    return [pc for pc in pcs if any(pc in s["results"] for s in systems)]

def iteration_table(systems, pcs, max_it):
    """Arrays of shape (pcs, systems): iterations (max_it on failure), converged, and run."""
    its = np.full((len(pcs), len(systems)), np.nan)
    converged = np.zeros(its.shape, dtype=bool)
    ran = np.zeros(its.shape, dtype=bool)
    for j, system in enumerate(systems):
        for i, pc in enumerate(pcs):
            result = system["results"].get(pc)
            if result is None:
                continue
            ran[i, j] = True
            converged[i, j] = bool(result["converged"])
            its[i, j] = max(result["it"], 1) if converged[i, j] else max_it
    return its, converged, ran

def print_systems(systems):
    print(f"{'category':<11}{'operator':<22}  parameters")
    for system in systems:
        print(f"{system['category']:<11}{system['operator']:<22}  {describe(system['params'])}")
    counts = {c: sum(s["category"] == c for s in systems) for c in CATEGORIES}
    print("Systems per category: " + ", ".join(f"{c} {k}" for c, k in counts.items()))

# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def caption_scope(solver, systems):
    operators, sizes = [], []
    for system in systems:
        if system["operator"] not in operators:
            operators.append(system["operator"])
        if system["n"] not in sizes:
            sizes.append(system["n"])
    names = ", ".join(OPERATOR_LABELS[op] for op in operators)
    scope = f"n = {', '.join(str(n) for n in sizes)}, {len(systems)} systems from the {names} " \
            f"operator{'s' if len(operators) > 1 else ''}"
    return f"{solver.upper()}, {scope}" if solver else scope

def plot_category_heatmap(systems, pcs, solver, max_it, outdir):
    order = sorted(range(len(systems)), key=lambda j: CATEGORIES.index(systems[j]["category"]))
    systems = [systems[j] for j in order]
    its, converged, ran = iteration_table(systems, pcs, max_it)

    fig, ax = plt.subplots(figsize=(IEEE_PAGE_WIDTH, 3.2), layout="constrained")
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad(NOT_RUN_COLOR)
    image = ax.imshow(np.ma.masked_where(~converged, its), aspect="auto", cmap=cmap,
                      norm=LogNorm(1, max_it), interpolation="nearest")
    failed = np.ma.masked_where(~(ran & ~converged), np.ones(its.shape))
    ax.imshow(failed, aspect="auto", cmap=ListedColormap([FAILED_COLOR]), interpolation="nearest")
    fig.colorbar(image, ax=ax, label=f"{solver_label(solver)} iterations", pad=0.01)

    ax.set_yticks(range(len(pcs)), pcs)

    # Operator blocks along the bottom, categories along the top.
    def blocks(key):
        found, start = [], 0
        for j in range(1, len(systems) + 1):
            if j == len(systems) or systems[j][key] != systems[start][key] or \
                    systems[j]["category"] != systems[start]["category"]:
                found.append((start, j, systems[start][key]))
                start = j
        return found

    operator_blocks = blocks("operator")
    ax.set_xticks([(start + stop - 1) / 2.0 for start, stop, _ in operator_blocks],
                  [f"{OPERATOR_LABELS[name]} ({stop - start})" for start, stop, name in operator_blocks])
    ax.tick_params(axis="x", length=0)
    for start, stop, _ in operator_blocks[1:]:
        ax.axvline(start - 0.5, color="white", linewidth=0.8)
    for start, stop, name in blocks("category"):
        if start > 0:
            ax.axvline(start - 0.5, color="black", linewidth=1.2)
        ax.text((start + stop - 1) / 2.0, -0.7, name, ha="center", va="bottom",
                color=CATEGORY_COLORS[name], fontweight="bold")

    handles = [Patch(color=FAILED_COLOR, label="not converged")]
    if not ran.all():
        handles.append(Patch(color=NOT_RUN_COLOR, label="not run"))
    fig.legend(handles=handles, loc="outside upper right", ncol=len(handles))

    caption = (f"Iterations of each preconditioner on each system, with systems grouped by PDE category "
               f"({caption_scope(solver, systems)}).")
    save_figure(fig, outdir, "category_heatmap.png", caption)

# ---------------------------------------------------------------------------
# Observer
# ---------------------------------------------------------------------------

def survey_systems(op, pcs, n, params_set, results):
    return [make_system(op, n, params, dict(zip(pcs, results[j]))) for j, params in enumerate(params_set)]

def draw_category_clusters(systems, pcs, solver, max_it, outdir):
    pcs = survey_pcs(systems, pcs)
    with plt.rc_context(STYLE):
        plot_category_heatmap(systems, pcs, solver, max_it, outdir)

def plot_category_clusters(op, pcs, n, params_set, results):
    systems = survey_systems(op, pcs, n, params_set, results)
    draw_category_clusters(systems, pcs, survey_setting("solver"),
                           survey_setting("max_it", DEFAULT_MAX_IT), observer_outdir(CLUSTERING_PATH, op, n))

# ---------------------------------------------------------------------------
# Command line (standalone, across operators)
# ---------------------------------------------------------------------------

def main(argv=None):
    args = cached_survey_parser("PDE category heatmap across cached surveys", CLUSTERING_PATH).parse_args(argv)
    plt.switch_backend("Agg")

    printed = False
    for solver in args.solvers:
        systems = load_systems(solver, args)
        if not systems:
            print(f"No cached surveys for {solver}, skipping.")
            continue
        if not printed:
            print_systems(systems)
            printed = True

        outdir = os.path.join(args.outdir, solver)
        draw_category_clusters(systems, args.pcs, solver, args.max_it, outdir)
        print(f"Wrote category_heatmap to {outdir}")

if __name__ == "__main__":
    main()
