"""
Linear system assembly helpers and solver.

Phase 1: dense (24x24) single-element only.
Phase 2: will extend to sparse assembly over many elements.
"""

import numpy as np


def apply_bcs(K, f, constrained_dofs, prescribed_values=None):
    """
    Apply Dirichlet boundary conditions by row/column elimination.

    For each constrained DOF i with prescribed displacement u_i = u_bar:
      1. f -= K[:,i] * u_bar    (move prescribed-displacement contribution to RHS)
      2. Zero out row i and column i in K
      3. Set K[i,i] = 1,  f[i] = u_bar

    This preserves matrix symmetry and is equivalent to the standard
    partitioned-system approach (Cook et al. §2.10).

    Parameters
    ----------
    K                : (n,n) stiffness matrix
    f                : (n,)  load vector
    constrained_dofs : list of int, DOF indices to constrain
    prescribed_values: list of float, prescribed displacements (default: all 0)

    Returns
    -------
    K_mod, f_mod : modified copies (originals unchanged)
    """
    if prescribed_values is None:
        prescribed_values = np.zeros(len(constrained_dofs))

    K = K.copy().astype(float)
    f = f.copy().astype(float)

    for dof, val in zip(constrained_dofs, prescribed_values):
        f     -= K[:, dof] * val   # absorb non-zero BC into RHS
        f[dof] = val
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0

    return K, f


def solve_linear(K, f):
    """
    Solve K u = f.

    Phase 1: dense numpy solver (fine for 24x24).
    Phase 2 will replace with scipy.sparse.linalg.spsolve.
    """
    return np.linalg.solve(K, f)
