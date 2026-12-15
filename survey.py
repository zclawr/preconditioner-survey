import argparse
import csv
import itertools
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import util
from util import DEFAULT_PCS, save_figure
from cycler import cycler
from paths import CACHE_PATH, SPECTRUM_PATH, RESIDUALS_PATH, ITS_PATH, WALLCLOCK_PATH
from style import IEEE_COLUMN_WIDTH, IEEE_PAGE_WIDTH, IEEE_FONT_SIZE, OKABE_ITO, LINESTYLES

import petsc4py
from petsc4py import PETSc 

from solve import linear_solve, operator_map, parameter_gen_map
from visualizations.spectral import cluster_statistics, plot_parametric_spectrum
from visualizations.clustering import plot_category_clusters

DEFAULT_OBSERVERS = ["eigenspectrum", "solver_residuals", "solver_its", "solve_wallclock"]

# NOTE: The following styles and plotting logic was written with the help of AI, 
# in-keeping with the course's AI policy.

def apply_ieee_style():
    """Set matplotlib defaults for figures destined for an IEEE-style paper.

    Times New Roman text (STIX math, which matches Times), 8 pt type at
    single-column width, a colorblind-safe palette, and fonts embedded as
    TrueType (IEEE PDF eXpress rejects Type 3 fonts). Lines cycle through
    7 colors x 4 linestyles, so up to 28 series are distinguishable and
    remain so in grayscale print.
    """
    n_styles = len(OKABE_ITO) * len(LINESTYLES)
    line_cycle = cycler(
        color=[OKABE_ITO[i % len(OKABE_ITO)] for i in range(n_styles)],
        linestyle=[LINESTYLES[i % len(LINESTYLES)] for i in range(n_styles)],
    )
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": IEEE_FONT_SIZE,
        "axes.labelsize": IEEE_FONT_SIZE,
        "axes.titlesize": IEEE_FONT_SIZE,
        "xtick.labelsize": IEEE_FONT_SIZE - 1,
        "ytick.labelsize": IEEE_FONT_SIZE - 1,
        "legend.fontsize": IEEE_FONT_SIZE - 1,
        "axes.prop_cycle": line_cycle,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "legend.frameon": False,
        "legend.handlelength": 2.6,  # long enough to show the linestyle
        "figure.figsize": (IEEE_COLUMN_WIDTH, 2.6),
        "figure.constrained_layout.use": True,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def make_caption(description, op, n, params):
    """Build a caption sentence carrying what the plot title used to show."""
    parts = [f"n = {n}"]
    for key, value in params.items():
        if isinstance(value, (float, np.floating)):
            value = f"{value:g}"
        parts.append(f"{key} = {value}")
    return f"{description} for the {op} operator ({', '.join(parts)})."

def run_survey(args):
    op = operator_map[args.operator]
    param_gen = parameter_gen_map[args.operator]
    nparams = len(param_gen(args.n[0]))
    
    history = np.zeros(shape=(len(args.n), nparams, len(args.pcs)), dtype=object)

    for i in range(len(args.n)):
        n = args.n[i]
        params_set = param_gen(n)
        for j in range(nparams):
            params = params_set[j]
            A, b = op(n, **params)
            for k in range(len(args.pcs)):
                pc = args.pcs[k]
                print(f'Solving {args.operator} with params: {params} with n={n} preconditioned by: {pc}')
                result = linear_solve(A,b, args.solver, pc, args.rtol, args.max_it, args.gmres_restart)
                history[i,j,k] = result
    return history

def get_plot_path(op, n, params, pc=None):
    if pc == None:
        figdir = os.path.join(op, f'n_{n}')
        figname = f'{str(params)}.png'
    else:
        figdir = os.path.join(op, f'n_{n}', pc)
        figname = f'{str(params)}.png'
    return figdir, figname

def visualize_results(args, results):
    ns, nparams, _ = results.shape
    for i in range(ns):
        n = args.n[i]
        params_set = parameter_gen_map[args.operator](n)
        for j in range(nparams):
            params = params_set[j]
            for observer in args.observers:
                if observer in observer_map:
                    observer_map[observer](args.operator, args.pcs, n, params, results[i,j])
        # Survey observers compare systems across params
        for observer in args.observers:
            if observer in survey_observer_map:
                survey_observer_map[observer](args.operator, args.pcs, n, params_set, results[i])

# NOTE: The following plot_{observer} functions have been modified with the help of AI to use 
# the improved styling defined under the note comment above, in-keeping with the course's AI policy.
def plot_residuals(op, pcs, n, params, results):
    num_pcs = len(pcs)
    its = np.zeros(shape=(num_pcs))
    for i in range(num_pcs):
        it = results[i]['it']
        its[i] = int(it)
    
    max_it = int(np.max(its))
    resized_residuals = np.zeros(shape=(num_pcs, max_it))
    t = np.arange(0,max_it)
    fig, ax = plt.subplots()
    for i in range(num_pcs):
        pc = pcs[i]
        res = results[i]['residuals']
        try:
            resized_residuals[i, :int(its[i])] = res[:-1]
        except: # TODO: Look into PETSc to avoid this weird duct tape fix
            resized_residuals[i, :int(its[i])] = res[:]
        ax.loglog(t, resized_residuals[i], label=pc)
    ax.legend(ncol=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel(f'{args.solver.upper()} residual')

    figdir, figname = get_plot_path(op, n, params)
    caption = make_caption(f'{args.solver.upper()} residual history by preconditioner', op, n, params)
    save_figure(fig, os.path.join(RESIDUALS_PATH, figdir), figname, caption)

def plot_bars(ax, pcs, values):
    ax.bar(pcs, values, color=OKABE_ITO[1], edgecolor="black", linewidth=0.5)
    ax.tick_params(axis="x", rotation=45, length=0)

def plot_iterations(op, pcs, n, params, results):
    num_pcs = len(pcs)
    its = []
    for i in range(num_pcs):
        its.append(results[i]['it'])
    fig, ax = plt.subplots()
    plot_bars(ax, pcs, its)
    ax.set_ylabel(f'{args.solver.upper()} iterations')

    figdir, figname = get_plot_path(op, n, params)
    caption = make_caption(f'{args.solver.upper()} iteration count by preconditioner', op, n, params)
    save_figure(fig, os.path.join(ITS_PATH, figdir), figname, caption)

def plot_wallclock(op, pcs, n, params, results):
    num_pcs = len(pcs)
    wallclocks = []
    for i in range(num_pcs):
        wallclocks.append(results[i]['total_wallclock'])
    fig, ax = plt.subplots()
    plot_bars(ax, pcs, wallclocks)
    ax.set_ylabel('Total wallclock (s)')

    figdir, figname = get_plot_path(op, n, params)
    caption = make_caption('Total wallclock time by preconditioner', op, n, params)
    save_figure(fig, os.path.join(WALLCLOCK_PATH, figdir), figname, caption)

def plot_spectrum(op, pcs, n, params, results):
    num_pcs = len(pcs)
    labels = ["(a) Unpreconditioned", "(b) Preconditioned"]
    for i in range(num_pcs):
        spectra = results[i]["spectra"]
        fig, axes = plt.subplots(1, 2, figsize=(IEEE_PAGE_WIDTH, 3.0))
        for ax, eigenvalues, label in zip(axes, spectra, labels):
            stats = cluster_statistics(eigenvalues)
            ax.axhline(0.0, color="gray", linewidth=0.5, linestyle="-")
            ax.axvline(0.0, color="gray", linewidth=0.5, linestyle="-")
            ax.scatter(eigenvalues.real, eigenvalues.imag, s=6, alpha=0.5,
                       color=OKABE_ITO[1], linewidths=0, label="eigenvalue")
            ax.plot(stats["center"].real, stats["center"].imag, linestyle="none",
                    marker="+", color=OKABE_ITO[2], markersize=10, markeredgewidth=1.2,
                    label="mean")
            # Subfigure label sits under the axis, where IEEE puts it
            ax.set_xlabel(f"Re\n{label}")
            ax.set_ylabel("Im")
            ax.legend()

        figdir, figname = get_plot_path(op, n, params, pc=pcs[i])
        caption = make_caption(f'Eigenvalue spectrum with the {pcs[i]} preconditioner', op, n, params)
        save_figure(fig, os.path.join(SPECTRUM_PATH, figdir), figname, caption)

observer_map = {
    "eigenspectrum": plot_spectrum,
    "solver_residuals": plot_residuals,
    "solver_its": plot_iterations,
    "solve_wallclock": plot_wallclock
}

# Results indexed by (params, pc), which has 1 more degree of freedom than the above observers. 
survey_observer_map = {
    "category_clusters": plot_category_clusters,
    "parametric_spectrum": plot_parametric_spectrum
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preconditioner survey settings")
    parser.add_argument("-op", "--operator", default="poisson")
    parser.add_argument("-n", "--n", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("-p", "--pcs", nargs="+", default=DEFAULT_PCS)
    parser.add_argument("-ob", "--observers", nargs="+", default=DEFAULT_OBSERVERS,
                        choices=list(observer_map) + list(survey_observer_map))
    parser.add_argument("-s", "--solver", default="gmres")
    parser.add_argument("-t", "--rtol", type=float, default=1e-8)
    parser.add_argument("-i", "--max-it", type=int, default=1000)
    parser.add_argument("-r", "--gmres-restart", type=int, default=20)
    parser.add_argument("-O", "--outdir", default="results")
    parser.add_argument("--plot", action="store_true")
    
    args, petsc_args = parser.parse_known_args(sys.argv[1:])
    petsc4py.init([sys.argv[0]] + petsc_args)

    # Do not run if cached results already exist (not impacted by observers)
    if not util.results_exist(args, CACHE_PATH):
        results = run_survey(args)
        fpath = util.save_results(args, CACHE_PATH, results)
        print(f'Cached results at {fpath}')
    else:
        print(f'Found cached results for the same arguments!')
        results, fpath = util.load_results(args, CACHE_PATH)
        if len(results) == 0:
            print(f'Error loading cached results from {fpath}')
        else:
            print(f'Loaded cached results from {fpath}')
    if args.plot:
        util.configure(solver=args.solver, max_it=args.max_it)
        apply_ieee_style()
        visualize_results(args, results)
   