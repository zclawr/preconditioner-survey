import itertools
import numpy as np

from util import index_to_grid
from petsc4py import PETSc

# Solve a constant coefficient Helmholtz problem on a regular grid.
#     - u_{xx} - u_{yy} - k^2 u = 1 \quad\textsf{in}\quad [0,1]^2\\
#     u = 0 \quad\textsf{on the boundary.}
# The operator is symmetric, and is indefinite for large k

HELMHOLTZ_STENCILS = ["5-point", "9-point-cross", "9-point-box"]

def helmholtz_stencil(h, wavenumber, stencil):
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

    weights = {offset: w / h**2 for offset, w in weights.items()}
    # Only the center point has the reaction term.
    weights[(0, 0)] -= wavenumber**2
    return weights

def construct_operator(n, wavenumber=10.0, stencil="5-point"):
    if wavenumber < 0:
        raise ValueError("Wavenumber must be non-negative.")
    if stencil not in HELMHOLTZ_STENCILS:
        raise ValueError("Unknown stencil.")

    h = 1.0 / (n + 1)
    weights = helmholtz_stencil(h, wavenumber, stencil)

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

    rstart, rend = A.getOwnershipRange()
    for row in range(rstart, rend):
        i, j = index_to_grid(row,n)
        for (di, dj), w in weights.items():
            # Neighbors outside the grid are dropped due to u = 0 Dirichlet boundary
            if 0 <= i + di < n and 0 <= j + dj < n:
                column = (i + di) * n + (j + dj)
                A[row, column] = w

    A.assemblyBegin()
    A.assemblyEnd()

    b = A.createVecs()[1]
    b.set(1.0)

    return A, b

def generate_parameters(n, wavenumbers=(0.1, 0.5, 1.0, 5.0, 10.0, 20.0), stencils=HELMHOLTZ_STENCILS):
    params_set = []
    for wavenumber, stencil in itertools.product(wavenumbers, stencils):
        params = {"wavenumber": wavenumber, "stencil": stencil}
        params_set.append(params)
    return params_set
