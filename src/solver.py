"""
Linear system assembly helpers and solver.

Phase 1: dense (24x24) single-element only.
Phase 2: sparse assembly over many elements via scipy.sparse.
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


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
    """Solve K u = f (dense, for single-element 24x24 systems)."""
    return np.linalg.solve(K, f)


def apply_bcs_sparse(K_csr, f, constrained_dofs, prescribed_values=None):
    """
    Apply Dirichlet BCs to a sparse CSR stiffness matrix.

    Same row/column elimination as apply_bcs (Cook et al. §2.10):
      1. f -= K[:,dof] * val     (absorb prescribed displacement into RHS)
      2. Zero row dof and column dof in K
      3. K[dof,dof] = 1,  f[dof] = val

    Uses LIL format internally for efficient row/col zeroing, returns CSR.

    Parameters
    ----------
    K_csr            : scipy.sparse.csr_matrix
    f                : (n,) load vector
    constrained_dofs : list[int]
    prescribed_values: list[float] or None  (defaults to zeros)

    Returns
    -------
    K_mod : scipy.sparse.csr_matrix
    f_mod : np.ndarray (n,)
    """
    if prescribed_values is None:
        prescribed_values = np.zeros(len(constrained_dofs))

    f = f.copy().astype(float)
    K = lil_matrix(K_csr)

    for dof, val in zip(constrained_dofs, prescribed_values):
        col_vals = K[:, dof].toarray().ravel()
        f       -= col_vals * val
        f[dof]   = val
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0

    return K.tocsr(), f


def solve_sparse(K_csr, f):
    """
    Solve K u = f using scipy sparse direct solver (SuperLU).
    Suitable for systems up to ~10^5 DOFs.
    """
    return spsolve(K_csr, f)
