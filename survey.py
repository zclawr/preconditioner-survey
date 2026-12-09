import argparse
import csv
import itertools
import sys
import os
import matplotlib.pyplot as plt
import numpy as np

import petsc4py
from petsc4py import PETSc 

from solve import linear_solve, operator_map, parameter_gen_map
from spectral import cluster_statistics

DEFAULT_PCS = ["none", "jacobi", "sor", "ilu", "icc", "bjacobi", "asm", "gamg", "hypre"]
DEFAULT_OBSERVERS = ["eigenspectrum", "solver_residuals", "solver_its", "solve_wallclock"]

RESULTS_PATH = "./results"
SPECTRUM_PATH = os.path.join(RESULTS_PATH, "spectrum")
RESIDUALS_PATH = os.path.join(RESULTS_PATH, "residuals")
ITS_PATH = os.path.join(RESULTS_PATH, "its")
WALLCLOCK_PATH = os.path.join(RESULTS_PATH, "wallclock")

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
                observer_map[observer](args.operator, args.pcs, n, params, results[i,j])

def plot_residuals(op, pcs, n, params, results):
    num_pcs = len(pcs)
    its = np.zeros(shape=(num_pcs))
    for i in range(num_pcs):
        it = results[i]['it']
        its[i] = int(it)
    
    max_it = int(np.max(its))
    resized_residuals = np.zeros(shape=(num_pcs, max_it))
    t = np.arange(0,max_it)
    for i in range(num_pcs):
        pc = pcs[i]
        res = results[i]['residuals']
        try:
            resized_residuals[i, :int(its[i])] = res[:-1]
        except: # TODO: Look into PETSc to avoid this weird duct tape fix
            resized_residuals[i, :int(its[i])] = res[:]
        plt.loglog(t, resized_residuals[i], label=pc)
    plt.legend()
    plt.xlabel('t')
    plt.ylabel(f'{args.solver} residual')
    plt.title(f'{op} with {params} at n={n}')

    figdir, figname = get_plot_path(op, n, params)
    os.makedirs(os.path.join(RESIDUALS_PATH, figdir), exist_ok=True)
    plt.savefig(os.path.join(RESIDUALS_PATH, figdir, figname))

    plt.close()

def plot_iterations(op, pcs, n, params, results):
    num_pcs = len(pcs)
    its = []
    for i in range(num_pcs):
        its.append(results[i]['it'])
    plt.bar(pcs,its)
    plt.ylabel(f'{args.solver} iterations')
    plt.title(f'{op} with {params} at n={n}')

    figdir, figname = get_plot_path(op, n, params)
    os.makedirs(os.path.join(ITS_PATH, figdir), exist_ok=True)
    plt.savefig(os.path.join(ITS_PATH, figdir, figname))
    
    plt.close()

def plot_wallclock(op, pcs, n, params, results):
    num_pcs = len(pcs)
    wallclocks = []
    for i in range(num_pcs):
        wallclocks.append(results[i]['total_wallclock'])
    plt.bar(pcs,wallclocks)
    plt.ylabel(f'Total wallclock (s)')
    plt.title(f'{op} with {params} at n={n}')

    figdir, figname = get_plot_path(op, n, params)
    os.makedirs(os.path.join(WALLCLOCK_PATH, figdir), exist_ok=True)
    plt.savefig(os.path.join(WALLCLOCK_PATH, figdir, figname))
    
    plt.close()

def plot_spectrum(op, pcs, n, params, results):
    num_pcs = len(pcs)
    labels = ["unpreconditioned", "preconditioned"]
    for i in range(num_pcs):
        spectra = results[i]["spectra"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, eigenvalues, label in zip(axes, spectra, labels):
            stats = cluster_statistics(eigenvalues)
            ax.scatter(eigenvalues.real, eigenvalues.imag, s=8, alpha=0.5)
            ax.plot(stats["center"].real, stats["center"].imag, "r+", markersize=12, label="mean")
            ax.axhline(0.0, color="gray", linewidth=0.5)
            ax.axvline(0.0, color="gray", linewidth=0.5)
            ax.set_xlabel("Re")
            ax.set_ylabel("Im")
            ax.set_title(
                f'{label}\n'
            )
            ax.legend()
        fig.tight_layout()

        figdir, figname = get_plot_path(op, n, params, pc=pcs[i])
        os.makedirs(os.path.join(SPECTRUM_PATH, figdir), exist_ok=True)
        plt.savefig(os.path.join(SPECTRUM_PATH, figdir, figname))
        plt.close(fig)

observer_map = {
    "eigenspectrum": plot_spectrum,
    "solver_residuals": plot_residuals,
    "solver_its": plot_iterations,
    "solve_wallclock": plot_wallclock
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preconditioner survey settings")
    parser.add_argument("-op", "--operator", default="poisson")
    parser.add_argument("-n", "--n", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("-p", "--pcs", nargs="+", default=DEFAULT_PCS)
    parser.add_argument("-ob", "--observers", nargs="+", default=DEFAULT_OBSERVERS)
    parser.add_argument("-s", "--solver", default="gmres")
    parser.add_argument("-t", "--rtol", type=float, default=1e-8)
    parser.add_argument("-i", "--max-it", type=int, default=1000)
    parser.add_argument("-r", "--gmres-restart", type=int, default=20)
    parser.add_argument("-O", "--outdir", default="results")
    parser.add_argument("--plot", action="store_true")
    
    args, petsc_args = parser.parse_known_args(sys.argv[1:])
    petsc4py.init([sys.argv[0]] + petsc_args)

    results = run_survey(args)

    visualize_results(args, results)

   