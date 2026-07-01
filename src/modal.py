"""
Phase 7 modal analysis: generalized eigenvalue solve for natural frequencies
and mode shapes, plus the Euler-Bernoulli analytical reference.

Theory
------
Free (unforced, undamped) vibration of the FE-discretized structure obeys
  M u_ddot + K u = 0.
Assuming harmonic motion u(t) = phi * sin(omega t) and substituting:
  K phi = omega^2 M phi
This is a generalized eigenvalue problem. The eigenvalues omega_n^2 are the
squared natural circular frequencies (rad/s)^2; the eigenvectors phi_n are
the mode shapes (the DEFORMED PATTERN the structure vibrates in at that
frequency, with arbitrary amplitude -- only the shape is physical).

  f_n = omega_n / (2 pi)     natural frequency in Hz

Boundary conditions for the eigenproblem
-----------------------------------------
A constrained (fixed) DOF has zero displacement at all times, so it stores
no strain energy AND no kinetic energy. Both K and M are restricted to the
free-DOF submatrix (row/column deletion), unlike the row/col-ELIMINATION
trick used for static loads (apply_bcs_sparse) which needs to preserve a
right-hand side; here there is no RHS, so simple deletion is correct and
simpler.

Why shift-invert (sigma=0)
-----------------------------
Iterative (Krylov/ARPACK, scipy eigsh) solvers converge fastest for
eigenvalues at the EXTREMES of the spectrum, and converge slowly or
unreliably for the algebraically SMALLEST eigenvalues directly (mode
'SM') when the matrix is large and ill-conditioned -- exactly the case
here, since we want the lowest (most structurally important) frequencies
out of thousands of DOFs. Shift-invert mode transforms the problem:
  (K - sigma M)^-1 M phi = theta phi,   theta = 1/(omega^2 - sigma)
With sigma=0, the eigenvalues omega^2 closest to zero (the lowest
frequencies) become the LARGEST theta, which ARPACK finds efficiently and
robustly. K is positive definite after BC removal (no rigid-body modes
remain once the base is fully fixed), so K - 0*M = K is non-singular and
shift-invert is well-posed. Reference: scipy.sparse.linalg.eigsh docs;
Cook, Malkus, Plesha & Witt, Ch. 11.

Analytical reference: Euler-Bernoulli cantilever beam
--------------------------------------------------------
For a uniform beam, fixed at one end and free at the other, the bending
natural frequencies are
  f_n = (beta_n L)^2 / (2 pi L^2) * sqrt(E I / (rho A))
where (beta_n L) are the roots of the cantilever characteristic equation
  cos(beta L) cosh(beta L) = -1
Reference: Blevins, "Formulas for Natural Frequency and Mode Shape" (1979),
Table 8-1 / Cook et al. The first five roots are tabulated below to
machine precision (no closed form exists; these are the standard published
values used throughout the structural dynamics literature).
"""

import numpy as np
from scipy.sparse.linalg import eigsh

# Roots (beta_n * L) of cos(bL)cosh(bL) = -1 for a fixed-free cantilever
# beam, first 5 modes. Blevins (1979) Table 8-1.
_BETA_L_CANTILEVER = np.array([1.875104, 4.694091, 7.854757,
                                10.995541, 14.137168])


def solve_modal(K, M, constrained_dofs, n_modes=6):
    """
    Solve  K phi = omega^2 M phi  for the n_modes lowest natural frequencies
    of the constrained structure.

    Parameters
    ----------
    K, M             : (N,N) sparse matrices, consistent stiffness and mass
    constrained_dofs : array-like of int, DOF indices to remove (fixed BCs)
    n_modes          : number of modes to extract (ascending frequency)

    Returns
    -------
    freqs_hz  : (n_modes,) ascending natural frequencies (Hz)
    modes     : (N_free, n_modes) mode shape vectors, free DOFs only,
                ascending-frequency column order
    free_dofs : (N_free,) global DOF indices the mode rows correspond to
    """
    all_dofs  = np.arange(K.shape[0])
    free_dofs = np.setdiff1d(all_dofs, constrained_dofs)

    K_free = K[np.ix_(free_dofs, free_dofs)].tocsc()
    M_free = M[np.ix_(free_dofs, free_dofs)].tocsc()

    eigvals, eigvecs = eigsh(K_free, k=n_modes, M=M_free,
                              sigma=0.0, which='LM')

    order   = np.argsort(eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # omega^2 should be >= 0; clip tiny negative numerical noise from a
    # near-rigid-body mode before taking the square root.
    omega2   = np.clip(eigvals, 0.0, None)
    freqs_hz = np.sqrt(omega2) / (2.0 * np.pi)

    return freqs_hz, eigvecs, free_dofs


def euler_bernoulli_cantilever_freq(E, I, rho, A, L, mode_n=1):
    """
    Analytical bending natural frequency (Hz) of mode `mode_n` for a
    uniform fixed-free (cantilever) Euler-Bernoulli beam:

      f_n = (beta_n L)^2 / (2 pi L^2) * sqrt(E I / (rho A))

    Parameters
    ----------
    E      : Young's modulus (Pa)
    I      : second moment of area of the cross-section (m^4)
    rho    : material density (kg/m^3)
    A      : cross-sectional area (m^2)
    L      : beam length (m)
    mode_n : 1-indexed bending mode number (1 = first/fundamental mode)
    """
    beta_l = _BETA_L_CANTILEVER[mode_n - 1]
    return (beta_l**2) / (2.0 * np.pi * L**2) * np.sqrt(E * I / (rho * A))
