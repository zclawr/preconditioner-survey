import os
import matplotlib.pyplot as plt
import numpy as np

from petsc4py import PETSc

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