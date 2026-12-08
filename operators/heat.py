import itertools
import numpy as np

from util import index_to_grid
from petsc4py import PETSc

# Solve the heat equation on a regular periodic grid.
#     u_t = \Delta u \quad\textsf{in}\quad [0,1)^d\\
#     u \textsf{ periodic in every direction.}

HEAT_STENCILS = ["5-point", "9-point-cross", "9-point-box"]

def heat_stencil(d, stencil):
    weights = dict()
    if stencil == "9-point-box":
        q = {-1: 1.0 / 6.0, 0: 4.0 / 6.0, 1: 1.0 / 6.0}
        for offset in itertools.product((-1, 0, 1), repeat=d):
            weights[offset] = 6.0 * np.prod([q[o] for o in offset])
        weights[(0,) * d] -= 6.0
    else:
        t = {-1: 1.0, 0: -2.0, 1: 1.0}
        if stencil == "9-point-cross":
            t = {-2: -1.0 / 12.0, -1: 16.0 / 12.0, 0: -30.0 / 12.0, 1: 16.0 / 12.0, 2: -1.0 / 12.0}
        for axis in range(d):
            for o, w in t.items():
                offset = tuple(o if a == axis else 0 for a in range(d))
                weights[offset] = weights.get(offset, 0.0) + w
    return weights

def assemble_heat_matrix(n, d, weights, scale):
    M = PETSc.Mat()
    M.create(comm=PETSc.COMM_WORLD)
    M.setSizes((n**d, n**d))
    M.setType(PETSc.Mat.Type.AIJ)
    M.setFromOptions()

    M.setPreallocationNNZ(len(weights))

    h = 1.0 / n
    rstart, rend = M.getOwnershipRange()
    for row in range(rstart, rend):
        index = []
        r = row
        for _ in range(d):
            r, i = index_to_grid(r, n)
            index.insert(0, i)
        for offset, w in weights.items():
            # Neighbors wrap due to periodic boundaries.
            column = 0
            for i, o in zip(index, offset):
                column = column * n + (i + o) % n
            value = scale * w / h**2
            if column == row:
                value += 1.0
            M[row, column] = value

    M.assemblyBegin()
    M.assemblyEnd()

    return M

def construct_heat_operator(n, d=2, dt=1e-3, stencil="5-point", theta=0.5):
    if d not in (1, 2, 3):
        raise ValueError("d must be 1, 2, or 3.")
    if n < 5:
        raise ValueError("Use n >= 5.")
    if not dt > 0:
        raise ValueError("dt must be positive.")
    if not 0 < theta <= 1:
        raise ValueError("Use 0 < theta <= 1.")
    if stencil not in HEAT_STENCILS:
        raise ValueError("Unknown stencil.")

    weights = heat_stencil(d, stencil)
    A = assemble_heat_matrix(n, d, weights, -theta * dt)
    B = assemble_heat_matrix(n, d, weights, (1.0 - theta) * dt)

    u0 = np.random.default_rng(0).standard_normal(n**d)
    u0 -= u0.mean()
    u, b = B.createVecs()
    rstart, rend = u.getOwnershipRange()
    u.setValues(range(rstart, rend), u0[rstart:rend])
    u.assemblyBegin()
    u.assemblyEnd()

    # The right-hand side of the first time step, b = B u^0.
    B.mult(u, b)

    # Clean up for memory management
    u.destroy()
    B.destroy()

    return A, b

def generate_heat_parameters(n, ds=(2,), dts=(1e-1, 1e-2, 1e-3, 1e-4), stencils=HEAT_STENCILS, thetas=(0.5, 1.0)):
    params_set = []
    for d, dt, stencil, theta in itertools.product(ds, dts, stencils, thetas):
        params = {"d": d, "dt": dt, "stencil": stencil, "theta": theta}
        params_set.append(params)
    return params_set
