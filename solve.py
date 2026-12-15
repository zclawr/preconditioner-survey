import sys
import petsc4py
import argparse
import time
from petsc4py import PETSc 

import operators.poisson
import operators.heat
import operators.convection_diffusion
import operators.helmholtz
import operators.burgers

from visualizations.spectral import preconditioned_operator, compute_spectrum

# Relevant commands
# -------------
# - Show the solution with ``-view_sol``.
# - Show the matrix with ``-view_mat``.
# - Change the resolution with ``-n``.
# - Use a direct solver by passing ``-ksp_type preonly -pc_type lu``.
# - Run in parallel on two processors using:
#
#   .. code-block:: console
#
#       mpiexec -n 2 python poisson2d.py

LOG_EVENTS = ["PCSetUp", "PCSetUpOnBlocks", "PCApply", "KSPSolve"]

operator_map = {
    "poisson": operators.poisson.construct_operator,
    "heat": operators.heat.construct_operator,
    "convection_diffusion": operators.convection_diffusion.construct_operator,
    "helmholtz": operators.helmholtz.construct_operator,
    "burgers": operators.burgers.construct_operator,
}

parameter_gen_map = {
    "poisson": operators.poisson.generate_parameters,
    "heat": operators.heat.generate_parameters,
    "convection_diffusion": operators.convection_diffusion.generate_parameters,
    "helmholtz": operators.helmholtz.generate_parameters,
    "burgers": operators.burgers.generate_parameters,
}

def snapshot_log():
    # Events are only recorded once logging is on.
    if not PETSc.Log.isActive():
        PETSc.Log.begin()
    snapshot = {name: PETSc.Log.Event(name).getPerfInfo() for name in LOG_EVENTS}
    snapshot["wallclock"] = time.perf_counter()
    return snapshot

def event_difference(start, end, name, field):
    return end[name][field] - start[name][field]

def pc_construction_cost(start, end):
    cost = {"time": 0.0, "flops": 0.0}
    for name in ("PCSetUp", "PCSetUpOnBlocks"):
        cost["time"] += event_difference(start, end, name, "time")
        cost["flops"] += event_difference(start, end, name, "flops")
    return cost

def pc_application_cost(start, end):
    count = event_difference(start, end, "PCApply", "count")
    total = event_difference(start, end, "PCApply", "time")
    return {
        "count": count,
        "time": total,
        "time_per_apply": total / count if count > 0 else 0.0,
        "flops": event_difference(start, end, "PCApply", "flops")
    }

def solve_wallclock(start, end):
    return {
        "wallclock": end["wallclock"] - start["wallclock"],
        "ksp_solve": event_difference(start, end, "KSPSolve", "time")
    }

def init():
    OptDB = PETSc.Options()

    # The user can specify a different number of points in each direction by passing -n
    n = OptDB.getInt('n', 5)
    h = 1.0 / (n + 1)

    A = PETSc.Mat()
    A.create(comm=PETSc.COMM_WORLD)
    A.setSizes((n * n, n * n))
    A.setType(PETSc.Mat.Type.AIJ)
    A.setFromOptions()

    # Insertion into some matrix types is vastly more efficient if we preallocate
    # space rather than allow this to happen dynamically. Here we hint the number
    # of nonzeros to be expected on each row.
    A.setPreallocationNNZ(5)

    return A,n,h

def linear_solve(A, b, solver="gmres", pc="gamg", rtol=1e-8, max_it=1000, gmres_restart=20):
    A.viewFromOptions('-view_mat')

    ksp = PETSc.KSP()
    ksp.create(comm=A.getComm())
    ksp.setType(solver)
    ksp.getPC().setType(pc)
    ksp.setOperators(A)
    ksp.setTolerances(rtol=rtol, max_it=max_it)
    if "gmres" in solver:
        ksp.setGMRESRestart(gmres_restart)
    #TODO: Verify whether this is the correct norm type, this was a little confusing in the docs
    ksp.setNormType(PETSc.KSP.NormType.NORM_UNPRECONDITIONED)
    ksp.setInitialGuessNonzero(False)
    # Allow user to force options from cmd line
    ksp.setFromOptions()

    x = A.createVecs()[0]
    history = []

    def monitor(ksp, it, rnorm): # check docs for monitor specs if you'd like to edit this
        history.append(rnorm)
    ksp.setMonitor(monitor)

    start = snapshot_log()
    ksp.setUp()
    setup = snapshot_log()
    ksp.solve(b, x)
    end = snapshot_log()

    PA = preconditioned_operator(ksp)

    result = {
        "it": ksp.getIterationNumber(),
        "converged": ksp.getConvergedReason() > 0,
        "residuals": history,
        "pc_construction": pc_construction_cost(start, end),
        "pc_application": pc_application_cost(setup, end),
        "solve": solve_wallclock(setup, end),
        "total_wallclock": end["wallclock"] - start["wallclock"],
        "spectra": [compute_spectrum(A), compute_spectrum(PA)]
    }

    x.viewFromOptions('-view_sol')
    # Clean up for memory management
    x.destroy()
    ksp.destroy()
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Configure preconditioner survey settings")
    parser.add_argument("operator", default='poisson', help="Available operators: {poisson, heat, convection_diffusion, helmholtz, burgers}")
    parser.add_argument("-n", "--n", type=int, default=32, help="Operator width n (where A is n x n)")
    parser.add_argument("-s", "--solver", default='gmres', help="Available solvers: {GMRES, LGMRES, RGMRES, CG}") #TODO: verify available solver types in PETSc
    parser.add_argument("-p", "--pc", default='gamg', help="Available preconditioners: {ilu, icc, gamg, hypre}") #TODO: verify available preconditioners in PETSc
    parser.add_argument("-t", "--rtol", type=float, default=1e-8, help="Residual tolerance")
    parser.add_argument("-i", "--max_it", type=int, default=1000, help="Maximum solver iterations")
    parser.add_argument("-r", "--gmres_restart", type=int, default=20, help="GMRES restart iterations")

    args, petsc_args = parser.parse_known_args()
    petsc4py.init([sys.argv[0]] + petsc_args)

    op_name = args.operator
    param_gen = parameter_gen_map[op_name]
    op = operator_map[op_name]
    params_set = param_gen(args.n)
    for params in params_set:
        print(f'Solving {op_name} with params: {params}')
        A, b = op(args.n, **params)
        result = linear_solve(A, b, args.solver, args.pc, args.rtol, args.max_it, args.gmres_restart)
        print()

