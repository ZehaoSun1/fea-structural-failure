"""
Phase 7 tests: consistent mass matrix and modal (generalized eigenvalue)
analysis.

Tests
-----
1. Element mass matrix symmetry.
2. Element mass matrix total-mass property: for one translational direction,
   sum of all M_e entries = rho * V (partition-of-unity identity).
3. Global M symmetry after assembly (shared-node accumulation).
4. Global M is symmetric positive DEFINITE (strictly, no zero eigenvalues --
   unlike K, every nonzero velocity field has positive kinetic energy, even
   rigid-body motion).
5. Cantilever beam validation: FEA fundamental bending frequency matches the
   analytical Euler-Bernoulli formula within 15% on an idealized rectangular
   beam (decoupled from the rocket tube's thin-shell/Q6 locking behaviour,
   mirroring the Phase 5 idealized-column buckling test).
6. Frequency convergence: FEA fundamental frequency approaches the
   analytical value as the beam mesh is refined.
"""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.element_h8 import mass_matrix
from src.assembly   import build_hex_mesh, assemble_global_K, assemble_global_M
from src.material   import isotropic_D
from src.modal      import solve_modal, euler_bernoulli_cantilever_freq

E, NU, RHO = 210e9, 0.3, 7800.0   # generic steel-like properties for unit tests
D = isotropic_D(E, NU)

CUBE = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=float)


# ---------------------------------------------------------------------------
# 1. Element mass matrix symmetry
# ---------------------------------------------------------------------------

def test_mass_matrix_symmetry():
    """M_e = integral(rho N^T N dV) is symmetric by construction (N^T N is)."""
    M_e = mass_matrix(CUBE, RHO)
    np.testing.assert_allclose(M_e, M_e.T, atol=1e-8,
        err_msg="Element mass matrix not symmetric")


# ---------------------------------------------------------------------------
# 2. Element mass matrix total-mass property
# ---------------------------------------------------------------------------

def test_mass_matrix_total_mass():
    """
    Partition-of-unity check: SUM_i SUM_j M_e[3i, 3j] (the x-translation
    sub-block) must equal rho * V, the total element mass.

    Proof: ones^T M_x ones = integral rho * (SUM_i N_i) * (SUM_j N_j) dV
                            = integral rho * 1 * 1 dV   (partition of unity)
                            = rho * V
    For a unit cube with rho=1, V=1, so the total must be exactly 1.
    """
    M_e = mass_matrix(CUBE, 1.0)
    x_block = M_e[0::3, 0::3]   # all x-DOF rows/cols (one per node)
    total_mass_x = x_block.sum()
    assert abs(total_mass_x - 1.0) < 1e-8, (
        f"Unit cube (rho=1, V=1): x-direction mass sum = {total_mass_x:.6f}, "
        f"expected 1.0")

    # Same property must hold independently for y and z translation blocks
    y_block = M_e[1::3, 1::3]
    z_block = M_e[2::3, 2::3]
    assert abs(y_block.sum() - 1.0) < 1e-8
    assert abs(z_block.sum() - 1.0) < 1e-8


# ---------------------------------------------------------------------------
# 3. Global M symmetry
# ---------------------------------------------------------------------------

def test_global_M_symmetry():
    """Global M must be symmetric (same scatter argument as global K)."""
    nodes, elements = build_hex_mesh(3, 2, 2, 1.0, 0.2, 0.2)
    M = assemble_global_M(nodes, elements, RHO)
    diff = M - M.T
    max_asym = np.abs(diff).max() if diff.data.size > 0 else 0.0
    max_M    = np.abs(M).max()
    rel_asym = max_asym / max_M
    assert rel_asym < 1e-12, (
        f"Global M not symmetric; relative asymmetry = {rel_asym:.3e}")


# ---------------------------------------------------------------------------
# 4. Global M is symmetric positive definite (strictly -- no zero modes)
# ---------------------------------------------------------------------------

def test_global_M_positive_definite():
    """
    Unlike K (which has 6 zero rigid-body eigenvalues for a free body),
    M must be strictly positive definite: ANY nonzero velocity field,
    including pure rigid-body translation/rotation, carries positive
    kinetic energy 0.5 * v^T M v > 0.
    """
    nodes, elements = build_hex_mesh(2, 2, 2, 1.0, 1.0, 1.0)
    M = assemble_global_M(nodes, elements, RHO)
    eigs = np.linalg.eigvalsh(M.toarray())
    assert eigs.min() > 0.0, (
        f"Global M has non-positive eigenvalue {eigs.min():.3e}; "
        f"mass matrix must be strictly positive definite")


# ---------------------------------------------------------------------------
# 5 & 6. Cantilever beam modal validation against Euler-Bernoulli
# ---------------------------------------------------------------------------

def _cantilever_fundamental_freq(nx, ny, nz, L=1.0, b=0.05, h=0.05,
                                  use_q6=True):
    """
    Build a slender rectangular cantilever beam (fixed at x=0), solve for
    its lowest natural frequency via the FEA modal solver.
    """
    nodes, elements = build_hex_mesh(nx, ny, nz, L, b, h)
    K = assemble_global_K(nodes, elements, D, use_q6=use_q6)
    M = assemble_global_M(nodes, elements, RHO)

    root_mask = np.abs(nodes[:, 0]) < 1e-14
    constrained = []
    for nid in np.where(root_mask)[0]:
        constrained += [3*nid, 3*nid+1, 3*nid+2]

    freqs_hz, _, _ = solve_modal(K, M, constrained, n_modes=3)
    return freqs_hz


def _euler_bernoulli_f1(L=1.0, b=0.05, h=0.05):
    """First bending mode about the (weaker bending-resistance) z-axis."""
    I = b * h**3 / 12.0   # bending in z, same convention as Phase 2 test
    A = b * h
    return euler_bernoulli_cantilever_freq(E, I, RHO, A, L, mode_n=1)


def test_cantilever_fundamental_frequency_matches_euler_bernoulli():
    """
    Idealized slender rectangular cantilever beam (L=1m, 5x5cm cross
    section, slenderness L/h=20): FEA fundamental frequency should match
    the analytical Euler-Bernoulli value within 15% on a moderately fine
    mesh. This isolates the mass-matrix/eigensolver correctness from the
    rocket tube's thin-shell behaviour (cf. Phase 5's idealized-column
    Euler buckling test).
    """
    freqs = _cantilever_fundamental_freq(nx=16, ny=2, nz=2, use_q6=True)
    f1_fea = freqs[0]
    f1_analytical = _euler_bernoulli_f1()

    rel_err = abs(f1_fea - f1_analytical) / f1_analytical
    assert rel_err < 0.15, (
        f"FEA f1 = {f1_fea:.2f} Hz, analytical = {f1_analytical:.2f} Hz, "
        f"rel err = {rel_err*100:.1f}% (> 15%)")


def test_cantilever_frequency_convergence():
    """
    As the beam mesh refines, the FEA fundamental frequency should approach
    the analytical Euler-Bernoulli value (error should not grow).
    """
    f1_analytical = _euler_bernoulli_f1()
    errors = []
    for nx in [4, 8, 16]:
        freqs = _cantilever_fundamental_freq(nx=nx, ny=2, nz=2, use_q6=True)
        err = abs(freqs[0] - f1_analytical) / f1_analytical
        errors.append(err)

    assert errors[-1] < errors[0], (
        f"Error did not improve with refinement: {errors[0]:.4f} -> "
        f"{errors[-1]:.4f}")


def test_cantilever_second_mode_above_first():
    """Natural frequencies must be returned in non-decreasing order."""
    freqs = _cantilever_fundamental_freq(nx=12, ny=2, nz=2, use_q6=True)
    assert np.all(np.diff(freqs) >= -1e-6), (
        f"Frequencies not ascending: {freqs}")
