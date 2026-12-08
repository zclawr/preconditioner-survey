import itertools
import numpy as np

from util import index_to_grid
from petsc4py import PETSc

# Solve a constant coefficient Poisson problem on a regular grid.
#     - u_{xx} - u_{yy} = 1 \quad\textsf{in}\quad [0,1]^2\\
#     u = 0 \quad\textsf{on the boundary.}

POISSON_STENCILS = ["5-point", "9-point-cross", "9-point-box"]

def poisson_stencil(stencil):
    weights = dict()
    if stencil == "9-point-box":
        q = {-1: 1.0 / 6.0, 0: 4.0 / 6.0, 1: 1.0 / 6.0}
        for offset in itertools.product((-1, 0, 1), repeat=2):
            weights[offset] = -6.0 * np.prod([q[o] for o in offset])
        weights[(0, 0)] += 6.0
    else:
        t = {-1: -1.0, 0: 2.0, 1: -1.0}
        if stencil == "9-point-cross":
            t = {-2: 1.0 / 12.0, -1: -16.0 / 12.0, 0: 30.0 / 12.0, 1: -16.0 / 12.0, 2: 1.0 / 12.0}
        for axis in range(2):
            for o, w in t.items():
                offset = tuple(o if a == axis else 0 for a in range(2))
                weights[offset] = weights.get(offset, 0.0) + w
    return weights

def construct_poisson_operator(n, stencil="5-point"):
    if stencil not in POISSON_STENCILS:
        raise ValueError("Unknown stencil.")

    weights = poisson_stencil(stencil)

    A = PETSc.Mat()
    A.create(comm=PETSc.COMM_WORLD)
    A.setSizes((n * n, n * n))
    A.setType(PETSc.Mat.Type.AIJ)
    A.setFromOptions()

    # Insertion into some matrix types is vastly more efficient if we preallocate
    # space rather than allow this to happen dynamically. Here we hint the number
    # of nonzeros to be expected on each row, which is the number of points in
    # the stencil.
    A.setPreallocationNNZ(len(weights))

    h = 1.0 / (n + 1)
    rstart, rend = A.getOwnershipRange()
    for row in range(rstart, rend):
        i, j = index_to_grid(row,n)
        for (di, dj), w in weights.items():
            # Neighbors outside the grid are dropped due to u = 0 Dirichlet boundary
            if 0 <= i + di < n and 0 <= j + dj < n:
                column = (i + di) * n + (j + dj)
                A[row, column] = w / h**2

    A.assemblyBegin()
    A.assemblyEnd()

    b = A.createVecs()[1]
    b.set(1.0)

    return A, b

def generate_poisson_parameters(n, stencils=POISSON_STENCILS):
    params_set = []
    for stencil in stencils:
        params = {"stencil": stencil}
        params_set.append(params)
    return params_set
