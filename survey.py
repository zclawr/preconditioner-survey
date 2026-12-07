import argparse
import csv
import itertools
import os
import sys
import matplotlib.pyplot as plt
import numpy as np

import petsc4py
from petsc4py import PETSc 

from solve import linear_solve, operator_map

DEFAULT_PCS = ["none", "jacobi", "sor", "ilu", "icc", "bjacobi", "asm", "gamg", "hypre"]

def run_survey(args):
    history = dict()
    op = operator_map[args.operator]
    for n in args.n:
        A, b = op(n)
        for pc in args.pcs:
            print(f'Solving {args.operator} with n={n} preconditioned by: {pc}')
            result = linear_solve(A,b, args.solver, pc, args.rtol, args.max_it, args.gmres_restart)
            history[pc] = result
        # Clean up for memory management
        A.destroy()
        b.destroy()
    return history

def plot_residuals(args, results):
    num_pcs = len(args.pcs)
    its = np.zeros(shape=(num_pcs))
    for i in range(num_pcs):
        pc = args.pcs[i]
        it = results[pc]['it']
        its[i] = int(it)
    
    max_it = int(np.max(its))
    resized_residuals = np.zeros(shape=(num_pcs, max_it))
    t = np.arange(0,max_it)
    for i in range(num_pcs):
        pc = args.pcs[i]
        res = results[pc]['residuals']
        resized_residuals[i, :int(its[i])] = res[:-1]
        plt.plot(t, resized_residuals[i], label=pc)
    plt.legend()
    plt.show()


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
    plot_residuals(args, results)
    # - Line plot iteration over values of n per preconditioner

   