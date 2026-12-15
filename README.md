# Characterizing preconditioner performance in discretized PDE systems

The project aims to study how properties of an underlying PDE and its discretization influence the structure of the resulting linear system and, in turn, which preconditioner is most effective for solving that system iteratively. We will compare PDE-level and discretization-level features—such as equation type, coefficient, mesh size, time step, and stencil, with resulting matrix-level features such as sparsity, symmetry, conditioning, and spectral behavior. The main goal is to determine which (inexpensive) features best predict a near-optimal solver–preconditioner configuration, and whether incorporating upstream PDE information provides useful predictive power beyond matrix properties alone. A longer-term goal is to identify relationships that generalize across problem sizes, parameter regimes, and possibly discretization methods.

## Preconditioners
- icc
- ilu
- asm
- gamg
- hypre
- bjacobi
- jacobi
- sor

## PDEs
- Poisson
- Heat
- Convection-Diffusion
- Helmholtz
- Burgers
