import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch

from paths import CLUSTERING_PATH
from style import IEEE_PAGE_WIDTH, OKABE_ITO, STYLE
from util import (DEFAULT_MAX_IT, OPERATOR_LABELS, cached_survey_parser, describe, load_cached_survey,
                  observer_outdir, save_figure, solver_label, survey_setting)

BURGERS_MAX_SPEED = 2.0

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

def survey_pcs(systems, pcs):
    """The preconditioners of `pcs` that were run on at least one system."""
    return [pc for pc in pcs if any(pc in s["results"] for s in systems)]

CATEGORIES = ["elliptic", "parabolic", "hyperbolic"]
CATEGORY_COLORS = dict(zip(CATEGORIES, [OKABE_ITO[1], OKABE_ITO[3], OKABE_ITO[2]]))

FAILED_COLOR = OKABE_ITO[2]
NOT_RUN_COLOR = "#DDDDDD"

# NOTE: The following styles and plotting logic were written with the help of AI, 
# in-keeping with the course's AI policy.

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