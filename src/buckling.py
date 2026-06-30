"""
Phase 5 linear buckling analysis: geometric stiffness and eigenvalue solve.

Theory
------
Linear (eigenvalue) buckling analysis finds the load multiplier λ at which
the total stiffness (elastic + geometric) loses positive definiteness — i.e.,
the structure becomes unstable.

Equilibrium of the pre-buckled state:  K u = F
Linearised stability condition:         (K + λ K_G) φ = 0

  K   — elastic stiffness (Phase 1–4, positive definite after BCs)
  K_G — geometric stiffness (initial stress stiffness), sign depends on stress
  φ   — buckling mode shape
  λ   — critical load multiplier (smallest positive value is the critical one)

K_G formulation (Cook, Malkus, Plesha & Witt, "Concepts and Applications of
Finite Element Analysis", 4th ed., Section 14.2):

  K_G = ∫_V  G^T Σ G  dV

where
  G  : (9×24) displacement-gradient matrix — maps nodal DOFs to the full
       nine-component displacement gradient tensor [∂u/∂x ... ∂w/∂z]
  Σ  : (9×9)  = block_diag(S, S, S), S = 3×3 Cauchy stress tensor

For compressive stress (σ < 0): K_G is negative semi-definite, reducing the
effective stiffness.  For tensile stress: K_G > 0, stiffening the structure.
Buckling occurs when the compressive K_G exactly cancels K.

The eigenvalue problem K φ = λ (−K_G) φ is solved via inverse iteration:
the operator A = K^{-1}(−K_G) has eigenvalues μ = 1/λ; finding the largest
|μ| gives the smallest (critical) λ.

Analytical reference formulas
------------------------------
Euler column (cantilever, fixed-free, L_eff = 2L):
  F_cr  = π² E I / (2L)²
  σ_cr  = F_cr / A_cs

Classical thin-shell axial buckling (Timoshenko & Gere, 1961):
  σ_cr  = E t / (R_avg √(3(1−ν²)))
  Practical σ_cr_pr = 0.6 × σ_cr  (empirical knockdown for imperfections)
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, LinearOperator, eigs

from .element_h8 import shape_functions, jacobian, b_matrix, _GP, _GW


# ---------------------------------------------------------------------------
# Element-level geometric stiffness
# ---------------------------------------------------------------------------

def _build_G(dN_phys):
    """
    9×24 displacement-gradient matrix G.

    Each column group (c, c+1, c+2) for node i handles (u_i, v_i, w_i):

      rows 0-2  (∂u/∂x, ∂u/∂y, ∂u/∂z): column c   filled with (∂N_i/∂x,y,z)
      rows 3-5  (∂v/∂x, ∂v/∂y, ∂v/∂z): column c+1 filled with (∂N_i/∂x,y,z)
      rows 6-8  (∂w/∂x, ∂w/∂y, ∂w/∂z): column c+2 filled with (∂N_i/∂x,y,z)

    dN_phys : (3,8)  physical derivatives; dN_phys[j,i] = ∂N_i/∂x_j
    """
    G = np.zeros((9, 24))
    for i in range(8):
        c  = 3 * i
        nx = dN_phys[0, i]   # ∂N_i/∂x
        ny = dN_phys[1, i]   # ∂N_i/∂y
        nz = dN_phys[2, i]   # ∂N_i/∂z
        G[0, c]   = nx;  G[1, c]   = ny;  G[2, c]   = nz   # ∂u
        G[3, c+1] = nx;  G[4, c+1] = ny;  G[5, c+1] = nz   # ∂v
        G[6, c+2] = nx;  G[7, c+2] = ny;  G[8, c+2] = nz   # ∂w
    return G


def _build_sigma(stress_voigt):
    """
    9×9 initial stress matrix Σ = block_diag(S, S, S).

    Voigt input: [σxx, σyy, σzz, τxy, τyz, τxz]
    3×3 Cauchy tensor S:
      [[σxx, τxy, τxz],
       [τxy, σyy, τyz],
       [τxz, τyz, σzz]]
    """
    sxx, syy, szz = stress_voigt[0], stress_voigt[1], stress_voigt[2]
    txy, tyz, txz = stress_voigt[3], stress_voigt[4], stress_voigt[5]
    S = np.array([[sxx, txy, txz],
                  [txy, syy, tyz],
                  [txz, tyz, szz]])
    Sigma = np.zeros((9, 9))
    Sigma[0:3, 0:3] = S
    Sigma[3:6, 3:6] = S
    Sigma[6:9, 6:9] = S
    return Sigma


def _geometric_stiffness_element(coords, D, u_elem):
    """
    24×24 geometric stiffness for one H8 element.

    K_G^e = ∫ G^T Σ G |J| dV_natural  (2×2×2 Gauss)

    Stress at each Gauss point: σ = D B u_elem  (standard H8 B matrix,
    same as postprocess.py but evaluated at all Gauss points rather than
    only the centroid).

    Parameters
    ----------
    coords : (8,3) physical node coordinates
    D      : (6,6) constitutive matrix
    u_elem : (24,) element nodal displacement vector
    """
    K_G = np.zeros((24, 24))
    for wi, xi in zip(_GW, _GP):
        for wj, eta in zip(_GW, _GP):
            for wk, zeta in zip(_GW, _GP):
                _, dN_dnat    = shape_functions(xi, eta, zeta)
                _, detJ, Jinv = jacobian(dN_dnat, coords)
                B             = b_matrix(dN_dnat, Jinv)

                # Voigt stress at this Gauss point from pre-buckling displacement
                stress = D @ (B @ u_elem)

                # Physical shape function derivatives: (3,8)
                # dN_phys[j,i] = ∂N_i/∂x_j  via chain rule Jinv @ dN_dnat
                dN_phys = Jinv @ dN_dnat

                G     = _build_G(dN_phys)        # (9,24)
                Sigma = _build_sigma(stress)      # (9,9)

                K_G += wi * wj * wk * detJ * (G.T @ Sigma @ G)
    return K_G


# ---------------------------------------------------------------------------
# Global geometric stiffness assembly
# ---------------------------------------------------------------------------

def assemble_geometric_K(nodes, elements, D, u):
    """
    Assemble global geometric stiffness matrix K_G (sparse CSR).

    Uses the same COO scatter + sum pattern as assemble_global_K.
    Negative for compressive pre-stress (destabilising), positive for tensile.

    Parameters
    ----------
    nodes    : (N_nodes, 3)
    elements : (N_elems, 8)
    D        : (6,6) constitutive matrix
    u        : (3*N_nodes,) pre-buckling nodal displacement vector

    Returns
    -------
    K_G : scipy.sparse.csr_matrix  (3*N_nodes × 3*N_nodes)
    """
    n_dof   = 3 * nodes.shape[0]
    n_elems = elements.shape[0]

    rows = np.empty(n_elems * 576, dtype=np.int32)
    cols = np.empty(n_elems * 576, dtype=np.int32)
    vals = np.empty(n_elems * 576, dtype=np.float64)

    for e, conn in enumerate(elements):
        coords = nodes[conn]
        u_elem = np.empty(24)
        for i, n in enumerate(conn):
            u_elem[3*i : 3*i+3] = u[3*n : 3*n+3]

        K_G_e = _geometric_stiffness_element(coords, D, u_elem)

        gdof = np.empty(24, dtype=np.int32)
        for i in range(8):
            gdof[3*i : 3*i+3] = [3*conn[i], 3*conn[i]+1, 3*conn[i]+2]

        ii = np.repeat(gdof, 24)
        jj = np.tile(gdof, 24)
        sl = slice(e * 576, e * 576 + 576)
        rows[sl] = ii
        cols[sl] = jj
        vals[sl] = K_G_e.ravel()

    return coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()


# ---------------------------------------------------------------------------
# Eigenvalue buckling solve
# ---------------------------------------------------------------------------

def solve_buckling(K, K_G, constrained_dofs, n_modes=5):
    """
    Linear eigenvalue buckling: find critical load multipliers λ.

    Eigenvalue problem:  K φ = λ (−K_G) φ
    (after removing constrained DOFs from both K and K_G)

    Method: K_free^{-1} factored once via SuperLU.
    Operator  A = K_free^{-1} (−K_G_free)  has eigenvalues μ = 1/λ.
    ARPACK finds the largest-magnitude μ → smallest (critical) λ.

    Parameters
    ----------
    K               : (N×N) sparse elastic stiffness matrix
    K_G             : (N×N) sparse geometric stiffness matrix
    constrained_dofs: array-like of DOF indices to suppress
    n_modes         : number of buckling modes to return

    Returns
    -------
    lambdas   : (n_modes,) float  critical load multipliers, ascending order
    modes     : (N_free, n_modes) buckling mode shape vectors (free DOFs)
    free_dofs : (N_free,) int     which global DOFs the modes correspond to
    """
    all_dofs  = np.arange(K.shape[0])
    free_dofs = np.setdiff1d(all_dofs, constrained_dofs)

    K_free  = K[np.ix_(free_dofs, free_dofs)].tocsc()
    KG_free = K_G[np.ix_(free_dofs, free_dofs)].tocsc()

    # Factor K_free (positive definite after BC elimination)
    K_lu = splu(K_free)

    def matvec(x):
        """A x = K^{-1} (−K_G) x — one LU backsolve per ARPACK iteration."""
        return K_lu.solve((-KG_free) @ x)

    n_free = len(free_dofs)
    A = LinearOperator((n_free, n_free), matvec=matvec, dtype=np.float64)

    # Largest eigenvalues of A = K^{-1}(−K_G)  →  smallest buckling multipliers
    mu, vecs = eigs(A, k=n_modes, which='LM', maxiter=10000, tol=1e-8)

    # Take real parts (imaginary parts are near-zero due to underlying symmetry)
    mu_real   = np.real(mu)
    vecs_real = np.real(vecs)

    # λ = 1/μ; filter out near-zero μ (zero-stress modes with no buckling)
    pos_mask     = mu_real > 1e-12
    lambdas_raw  = np.where(pos_mask, 1.0 / mu_real, np.inf)

    order   = np.argsort(lambdas_raw)
    lambdas = lambdas_raw[order[:n_modes]]
    modes   = vecs_real[:, order[:n_modes]]

    return lambdas, modes, free_dofs


# ---------------------------------------------------------------------------
# Analytical reference formulas
# ---------------------------------------------------------------------------

def tube_section_properties(R_o, t):
    """
    Second moment of area I and cross-sectional area A for a hollow cylinder.
    Returns (I, A) in m⁴ and m².
    """
    R_i = R_o - t
    I = np.pi / 4.0 * (R_o**4 - R_i**4)   # thin-wall bending: I = π(Ro⁴−Ri⁴)/4
    A = np.pi * (R_o**2 - R_i**2)
    return I, A


def analytical_euler_buckling(E, I, L, bc='cantilever'):
    """
    Critical Euler column buckling load F_cr (N).

    bc='cantilever': fixed-free; effective length L_eff = 2L → k = 2
    bc='pinned'    : pinned-pinned; L_eff = L → k = 1
    bc='fixed'     : fixed-fixed; L_eff = L/2 → k = 0.5

    F_cr = π² E I / L_eff²
    """
    k = {'cantilever': 2.0, 'pinned': 1.0, 'fixed': 0.5}.get(bc, 2.0)
    return np.pi**2 * E * I / (k * L)**2


def analytical_shell_buckling(E, nu, R_o, t):
    """
    Classical thin-shell axial buckling stress (Timoshenko & Gere, 1961;
    NASA SP-8007):

      σ_cr_theory   = E t / (R_avg √(3(1−ν²)))
      σ_cr_practical = 0.6 × σ_cr_theory  (60% knockdown for imperfections)

    Returns (σ_cr_theory, σ_cr_practical) in Pa.
    """
    R_avg  = R_o - 0.5 * t
    factor = np.sqrt(3.0 * (1.0 - nu**2))
    sigma_theory   = E * t / (R_avg * factor)
    sigma_practical = 0.6 * sigma_theory
    return sigma_theory, sigma_practical
