import itertools
import numpy as np

from util import index_to_grid
from petsc4py import PETSc

# Solve a constant coefficient convection-diffusion problem on a regular grid.
#     - \frac{1}{Pe} (u_{xx} + u_{yy}) + \beta_x u_x + \beta_y u_y = 1 \quad\textsf{in}\quad [0,1]^2\\
#     u = 0 \quad\textsf{on the boundary.}

CONVECTION_SCHEMES = ["upwind", "central"]

def convection_diffusion_stencil(h, peclet, angle, scheme):
    eps = 1.0 / peclet
    beta = (np.cos(angle), np.sin(angle))

    weights = {(0, 0): 4.0 * eps / h**2}
    for axis in range(2):
        b = beta[axis]
        for o in (-1, 1):
            offset = tuple(o if a == axis else 0 for a in range(2))
            if scheme == "central":
                weights[offset] = -eps / h**2 + o * b / (2 * h)
            else:
                # Only upstream neighbor has convection term.
                weights[offset] = -eps / h**2 - max(-o * b, 0.0) / h
                weights[(0, 0)] += max(-o * b, 0.0) / h
    return weights

def construct_operator(n, peclet=100.0, angle=np.pi / 4, scheme="upwind"):
    if not peclet > 0:
        raise ValueError("peclet must be positive.")
    if scheme not in CONVECTION_SCHEMES:
        raise ValueError("Unknown scheme.")

    h = 1.0 / (n + 1)
    weights = convection_diffusion_stencil(h, peclet, angle, scheme)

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

def generate_parameters(n, peclets=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), angles=(0.0, np.pi / 4), schemes=CONVECTION_SCHEMES):
    params_set = []
    for peclet, angle, scheme in itertools.product(peclets, angles, schemes):
        params = {"peclet": peclet, "angle": angle, "scheme": scheme}
        params_set.append(params)
    return params_set
