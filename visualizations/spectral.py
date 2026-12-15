import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from petsc4py import PETSc

from paths import PARAMETRIC_SPECTRUM_PATH
from style import IEEE_PAGE_WIDTH, STYLE
from util import OPERATOR_LABELS, describe, observer_outdir, save_figure, survey_setting
from visualizations.parametric_performance import (PARAMETER_LABELS, distinct_values, group_panels, panel_grid,
                                                   pc_styles, swept_parameters, use_log_axis)

CLUSTER_RADIUS = 0.1

def preconditioned_operator(ksp):
    # A M^{-1} (under right preconditioning) or M^{-1} A (under left preconditioning)
    return ksp.computeOperator()

def compute_spectrum(M, max_size=4096):
    size = M.getSize()[0]
    if size > max_size:
        raise ValueError(f"Operator has {size} rows, use at most {max_size} for a dense eigensolve.")

    D = M.convert(PETSc.Mat.Type.DENSE, PETSc.Mat())
    eigenvalues = np.linalg.eigvals(D.getDenseArray())
    # Clean up for memory management
    D.destroy()
    return eigenvalues

def cluster_statistics(eigenvalues):
    # Invariant to operator scaling
    center = eigenvalues.mean()
    magnitude = np.abs(eigenvalues)
    return {
        "center": center,
        "min": magnitude.min(),
        "max": magnitude.max(),
        "clustered": np.mean(np.abs(eigenvalues - center) <= CLUSTER_RADIUS * np.abs(center))
    }

SPECTRUM_LIMIT = 1e8
SPECTRUM_LINEAR = 2.0
SPECTRUM_LINEAR_DECADES = 4.0
SPECTRUM_DODGE = 0.012

def spectrum_moments(eigenvalues):
    mean = eigenvalues.mean()
    return {"mean": mean, "variance": float(np.mean(np.abs(eigenvalues - mean)**2))}

def dodge(x, index, count, log_x):
    shift = (index - (count - 1) / 2.0) * SPECTRUM_DODGE
    if log_x:
        return x * 10.0**shift
    span = x.max() - x.min()
    return x + shift * (span if span > 0 else 1.0)

# NOTE: The following styles and plotting logic were written with the help of AI, 
# in-keeping with the course's AI policy.

def plot_spectrum_parameter(op, pcs, n, params_set, results, x_param, solver, outdir):
    """Mean preconditioned eigenvalue of each preconditioner along `x_param`.

    One panel per setting of the operator's other parameters, as in
    parametric_performance.plot_parameter. Error bars are one standard deviation, the
    square root of the variance of the eigenvalues about their mean, so that they share
    the units of the axis.
    """
    panels = group_panels(params_set, x_param)
    styles = pc_styles(pcs)
    log_x = use_log_axis(distinct_values(params_set, x_param))

    nrows, ncols = panel_grid(len(panels))
    fig, axes = plt.subplots(nrows, ncols, figsize=(IEEE_PAGE_WIDTH, 2.3 * nrows + 0.6),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    any_clipped = False
    for ax, (fixed, points) in zip(axes.flat, panels):
        x = np.array([value for value, _ in points], dtype=float)
        for i, pc in enumerate(pcs):
            moments = [spectrum_moments(results[j][i]["spectra"][1]) for _, j in points]
            # The preconditioned operator is real, so its mean eigenvalue is real up to rounding.
            mean = np.array([m["mean"].real for m in moments])
            deviation = np.sqrt([m["variance"] for m in moments])
            inside = np.isfinite(mean) & (np.abs(mean) <= SPECTRUM_LIMIT)
            drawn = np.where(inside, mean, np.sign(np.nan_to_num(mean)) * SPECTRUM_LIMIT)
            any_clipped = any_clipped or not inside.all()

            style = styles[pc]
            xs = dodge(x, i, len(pcs), log_x)
            ax.plot(xs, drawn, color=style["color"], linestyle=style["linestyle"], linewidth=0.9)
            ax.errorbar(xs[inside], drawn[inside], yerr=deviation[inside], linestyle="none",
                        marker=style["marker"], color=style["color"], markersize=3.5,
                        elinewidth=0.6, capsize=1.5, capthick=0.6)
            ax.plot(xs[~inside], drawn[~inside], linestyle="none", marker=style["marker"],
                    markerfacecolor="white", markeredgecolor=style["color"], markersize=3.5)
        if log_x:
            ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=SPECTRUM_LINEAR, linscale=SPECTRUM_LINEAR_DECADES)
        ax.set_yticks([-1e8, -1e4, -1.0, 0.0, 1.0, 1e4, 1e8])
        ax.set_ylim(-SPECTRUM_LIMIT * 3, SPECTRUM_LIMIT * 3)
        ax.axhline(0.0, color="gray", linewidth=0.5)
        ax.grid(True, linewidth=0.3, alpha=0.5)
        if fixed:
            ax.set_title(describe(fixed), pad=2)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    for ax in axes[-1]:
        ax.set_xlabel(PARAMETER_LABELS.get(x_param, x_param))
    fig.supylabel("Mean preconditioned eigenvalue", fontsize=STYLE["axes.labelsize"])

    handles = [Line2D([], [], label=pc, markersize=3.5, linewidth=0.9, **styles[pc]) for pc in pcs]
    if any_clipped:
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                              markeredgecolor="gray", markersize=3.5, label="beyond axis limit"))
    fig.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), 5))

    scope = f"n = {n}, {OPERATOR_LABELS.get(op, op)} operator"
    if solver:
        scope = f"{solver.upper()}, {scope}"
    caption = (f"Mean eigenvalue of the preconditioned operator against {x_param} ({scope}). "
               f"Error bars are one standard deviation of the eigenvalues about their mean, each panel "
               f"holds the operator's other parameters fixed, and the vertical axis is linear between "
               f"-{SPECTRUM_LINEAR:g} and {SPECTRUM_LINEAR:g}.")
    save_figure(fig, outdir, f"{x_param}.png", caption)

def draw_parametric_spectrum(op, pcs, n, params_set, results, solver, outdir, x_params=None):
    """Draw one figure per swept parameter of the operator; returns the parameters drawn."""
    swept = swept_parameters(params_set, x_params)
    with plt.rc_context(STYLE):
        for x_param in swept:
            plot_spectrum_parameter(op, pcs, n, params_set, results, x_param, solver, outdir)
    return swept

def plot_parametric_spectrum(op, pcs, n, params_set, results):
    """Survey observer, called once per grid size with `results` indexed by (params, pc)."""
    draw_parametric_spectrum(op, pcs, n, params_set, results, survey_setting("solver"),
                             observer_outdir(PARAMETRIC_SPECTRUM_PATH, op, n))
