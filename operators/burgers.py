import itertools
import numpy as np

from util import index_to_grid
from petsc4py import PETSc

# Solve one linearized backward Euler step of the viscous Burgers equation on a regular periodic grid.
#     u_t + u (u_x + u_y) = \frac{1}{Re} (u_{xx} + u_{yy}) \quad\textsf{in}\quad [0,1)^2\\
#     u \textsf{ periodic in every direction.}
# Nonlinear term is Newton linearized about the initial state u^0, giving A u^1 = b with
#     A = I + dt (diag(u^0) D + diag(D u^0) - \frac{1}{Re} L),  b = u^0 + dt u^0 (D u^0)
# for D discretizing \partial_x + \partial_y and L discretizing the Laplacian.

CONVECTION_SCHEMES = ["upwind", "central"]

def initial_state(n):
    x = np.arange(n) / n
    grid = np.meshgrid(x, x, indexing="ij")
    # Sign changing: upwind direction varies over grid.
    return np.sum([np.sin(2.0 * np.pi * x) for x in grid], axis=0)

def derivative_stencil(h, c, scheme):
    weights = {(0, 0): 0.0}
    for axis in range(2):
        for o in (-1, 1):
            offset = tuple(o if a == axis else 0 for a in range(2))
            if scheme == "central":
                weights[offset] = o / (2 * h)
            elif o * c < 0:
                # Only upstream neighbor has convection term.
                weights[offset] = o / h
                weights[(0, 0)] -= o / h
    return weights

def get_row(u, i, j, h, dt, reynolds, scheme):
    n = u.shape[0]
    eps = 1.0 / reynolds
    c = u[i, j]

    weights = {(0, 0): 1.0 + 4.0 * dt * eps / h**2}
    for axis in range(2):
        for o in (-1, 1):
            offset = tuple(o if a == axis else 0 for a in range(2))
            weights[offset] = -dt * eps / h**2

    gradient = 0.0
    for (di, dj), w in derivative_stencil(h, c, scheme).items():
        # Neighbors wrap due to periodic boundaries.
        gradient += w * u[(i + di) % n, (j + dj) % n]
        weights[(di, dj)] += dt * c * w

    # Newton linearization adds the gradient of u^0 to the center point.
    weights[(0, 0)] += dt * gradient
    rhs = c + dt * c * gradient
    return weights, rhs

def construct_operator(n, reynolds=100.0, dt=1e-2, scheme="upwind"):
    if n < 3:
        raise ValueError("Use n >= 3.")
    if not reynolds > 0:
        raise ValueError("Reynolds number must be positive.")
    if not dt > 0:
        raise ValueError("dt must be positive.")
    if scheme not in CONVECTION_SCHEMES:
        raise ValueError("Unknown scheme.")

    h = 1.0 / n
    u0 = initial_state(n)

    A = PETSc.Mat()
    A.create(comm=PETSc.COMM_WORLD)
    A.setSizes((n * n, n * n))
    A.setType(PETSc.Mat.Type.AIJ)
    A.setFromOptions()

    # Insertion into some matrix types is vastly more efficient if we preallocate
    # space rather than allow this to happen dynamically. Here we hint the number
    # of nonzeros to be expected on each row, which is the number of points in
    # the stencil.
    A.setPreallocationNNZ(5)

    b = A.createVecs()[1]

    rstart, rend = A.getOwnershipRange()
    for row in range(rstart, rend):
        i, j = index_to_grid(row,n)
        weights, rhs = get_row(u0, i, j, h, dt, reynolds, scheme)
        for (di, dj), w in weights.items():
            # Neighbors wrap due to periodic boundaries.
            column = ((i + di) % n) * n + (j + dj) % n
            A[row, column] = w
        b[row] = rhs

    A.assemblyBegin()
    A.assemblyEnd()

    b.assemblyBegin()
    b.assemblyEnd()

    return A, b

def generate_parameters(n, reynolds=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), dts=(1e-1, 1e-2), schemes=CONVECTION_SCHEMES):
    params_set = []
    for re, dt, scheme in itertools.product(reynolds, dts, schemes):
        params = {"reynolds": re, "dt": dt, "scheme": scheme}
        params_set.append(params)
    return params_set
