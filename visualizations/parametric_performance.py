import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paths import PARAMETRIC_PATH
from style import IEEE_PAGE_WIDTH, LINESTYLES, STYLE
from util import (DEFAULT_MAX_IT, OPERATOR_LABELS, cached_survey_parser, describe, load_cached_survey,
                  observer_outdir, pc_colors, save_figure, solver_label, survey_setting)

# NOTE: The following styles and plotting logic were written with the help of AI, 
# in-keeping with the course's AI policy.

# A numeric parameter needs this many distinct values to get its own figure.
MIN_SWEEP_VALUES = 3

# Preconditioners with identical iteration counts draw on top of one another, so the
# marker and linestyle vary as well as the color.
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">"]

PARAMETER_LABELS = {
    "peclet": "Peclet number",
    "reynolds": "Reynolds number",
    "wavenumber": "Wavenumber $k$",
    "dt": "Time step $\\Delta t$",
    "angle": "Flow angle (rad)",
    "theta": "$\\theta$",
}

def is_numeric(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)

def distinct_values(params_set, name):
    values = []
    for params in params_set:
        if params[name] not in values:
            values.append(params[name])
    return values

def swept_parameters(params_set, requested=None):
    """Names of the parameters that get a figure, in the operator's own order."""
    names = list(params_set[0]) if params_set else []
    if requested:
        return [name for name in requested if name in names]
    swept = []
    for name in names:
        values = distinct_values(params_set, name)
        if len(values) >= MIN_SWEEP_VALUES and all(is_numeric(v) for v in values):
            swept.append(name)
    return swept

def group_panels(params_set, x_param):
    """Split the systems into panels: [(fixed parameters, [(x value, system index), ...]), ...].

    A panel holds the systems that agree on every parameter but `x_param`, ordered along it.
    """
    panels = {}
    for j, params in enumerate(params_set):
        fixed = {name: value for name, value in params.items() if name != x_param}
        panels.setdefault(describe(fixed), (fixed, []))[1].append((params[x_param], j))
    return [(fixed, sorted(points, key=lambda point: point[0])) for fixed, points in panels.values()]

def use_log_axis(values):
    values = np.asarray(values, dtype=float)
    return bool(np.all(values > 0) and values.max() / values.min() >= 100.0)

def pc_styles(pcs):
    colors = pc_colors(pcs)
    return {pc: {"color": colors[pc], "marker": MARKERS[i % len(MARKERS)],
                 "linestyle": LINESTYLES[i % len(LINESTYLES)]} for i, pc in enumerate(pcs)}

def panel_grid(count):
    ncols = 2 if count == 4 else min(count, 3)
    return int(np.ceil(count / ncols)), ncols

def plot_parameter(op, pcs, n, params_set, results, x_param, solver, max_it, outdir):
    """Iterations of each preconditioner along `x_param`, one panel per setting of the other parameters."""
    panels = group_panels(params_set, x_param)
    styles = pc_styles(pcs)
    log_x = use_log_axis(distinct_values(params_set, x_param))

    nrows, ncols = panel_grid(len(panels))
    fig, axes = plt.subplots(nrows, ncols, figsize=(IEEE_PAGE_WIDTH, 2.3 * nrows + 0.6),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    any_failed = False
    for ax, (fixed, points) in zip(axes.flat, panels):
        x = np.array([value for value, _ in points], dtype=float)
        for i, pc in enumerate(pcs):
            solves = [results[j][i] for _, j in points]
            converged = np.array([bool(result["converged"]) for result in solves])
            its = np.array([max(result["it"], 1) if ok else max_it for result, ok in zip(solves, converged)],
                           dtype=float)
            style = styles[pc]
            ax.plot(x, its, color=style["color"], linestyle=style["linestyle"], linewidth=0.9)
            ax.plot(x[converged], its[converged], linestyle="none", marker=style["marker"],
                    color=style["color"], markersize=3.5)
            ax.plot(x[~converged], its[~converged], linestyle="none", marker=style["marker"],
                    markerfacecolor="white", markeredgecolor=style["color"], markersize=3.5)
            any_failed = any_failed or not converged.all()
        if log_x:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.7, max_it * 1.6)
        ax.grid(True, linewidth=0.3, alpha=0.5)
        if fixed:
            ax.set_title(describe(fixed), pad=2)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    for ax in axes[-1]:
        ax.set_xlabel(PARAMETER_LABELS.get(x_param, x_param))
    fig.supylabel(f"{solver_label(solver)} iterations", fontsize=STYLE["axes.labelsize"])

    handles = [Line2D([], [], label=pc, markersize=3.5, linewidth=0.9, **styles[pc]) for pc in pcs]
    if any_failed:
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                              markeredgecolor="gray", markersize=3.5, label="not converged (at iteration limit)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), 5))

    scope = f"n = {n}, {OPERATOR_LABELS.get(op, op)} operator"
    if solver:
        scope = f"{solver.upper()}, {scope}"
    caption = (f"Iterations of each preconditioner against {x_param} ({scope}). "
               f"Each panel holds the operator's other parameters fixed.")
    save_figure(fig, outdir, f"{x_param}.png", caption)

def draw_parametric_performance(op, pcs, n, params_set, results, solver, max_it, outdir, x_params=None):
    """Draw one figure per swept parameter; returns the parameters drawn."""
    swept = swept_parameters(params_set, x_params)
    with plt.rc_context(STYLE):
        for x_param in swept:
            plot_parameter(op, pcs, n, params_set, results, x_param, solver, max_it, outdir)
    return swept

def plot_parametric_performance(op, pcs, n, params_set, results):
    draw_parametric_performance(op, pcs, n, params_set, results, survey_setting("solver"),
                                survey_setting("max_it", DEFAULT_MAX_IT),
                                observer_outdir(PARAMETRIC_PATH, op, n))