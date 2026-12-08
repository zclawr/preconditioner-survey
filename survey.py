import argparse
import csv
import itertools
import os
import sys
import matplotlib.pyplot as plt
import numpy as np

import petsc4py
from petsc4py import PETSc 

from solve import linear_solve, operator_map, parameter_gen_map

DEFAULT_PCS = ["none", "jacobi", "sor", "ilu", "icc", "bjacobi", "asm", "gamg", "hypre"]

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

def visualize_results(args, results):
    ns, nparams, _ = results.shape
    for i in range(ns):
        n = args.n[i]
        params_set = parameter_gen_map[args.operator](n)
        for j in range(nparams):
            params = params_set[j]
            plot_residuals(args.operator, args.pcs, n, params, results[i,j])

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
        resized_residuals[i, :int(its[i])] = res[:-1]
        plt.loglog(t, resized_residuals[i], label=pc)
    plt.legend()
    plt.xlabel('t')
    plt.ylabel(f'{args.solver} residual')
    plt.title(f'{op} with {params} at n={n}')
    plt.savefig(f'./results/{op}_{n}_{str(params)}.png')
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preconditioner survey settings")
    parser.add_argument("-op", "--operator", default="poisson")
    parser.add_argument("-n", "--n", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("-p", "--pcs", nargs="+", default=DEFAULT_PCS)
    parser.add_argument("-s", "--solver", default="gmres")
    parser.add_argument("-t", "--rtol", type=float, default=1e-8)
    parser.add_argument("-i", "--max-it", type=int, default=1000)
    parser.add_argument("-r", "--gmres-restart", type=int, default=20)
    parser.add_argument("-O", "--outdir", default="results")
    parser.add_argument("--plot", action="store_true")
    
    args, petsc_args = parser.parse_known_args(sys.argv[1:])
    petsc4py.init([sys.argv[0]] + petsc_args)

    results = run_survey(args)

    # - Line plot residuals over time per preconditioner
    visualize_results(args, results)
    # - Line plot iteration over values of n per preconditioner

   