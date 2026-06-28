"""
Phase 1 validation tests: single H8 element on a unit cube [0,1]^3.

Node layout (see element_h8.py for full description):
  Bottom face (z=0): node 0(0,0,0), 1(1,0,0), 2(1,1,0), 3(0,1,0)
  Top face    (z=1): node 4(0,0,1), 5(1,0,1), 6(1,1,1), 7(0,1,1)

Test hierarchy:
  1. Shape function algebra (partition of unity, Kronecker delta)
  2. Jacobian for unit cube (known closed-form answer)
  3. Stiffness matrix properties (symmetry, rigid-body modes)
  4. Uniaxial tension against analytical solution  <-- primary validation

The uniaxial-tension test is the key one: the exact displacement field for
uniform tension is LINEAR in x/y/z.  The H8 trilinear shape functions span
all linear polynomials, so the FEA must reproduce the exact answer to
machine precision (not just approximately).  Any significant error means
the B-matrix or Gauss quadrature implementation is wrong.
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.element_h8 import (
    shape_functions,
    jacobian,
    b_matrix,
    stiffness_matrix,
    stress_at_point,
)
from src.material import isotropic_D
from src.solver import apply_bcs, solve_linear


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Unit cube physical node coordinates (must match node ordering in element_h8.py)
CUBE_COORDS = np.array(
    [
        [0, 0, 0],  # node 0
        [1, 0, 0],  # node 1
        [1, 1, 0],  # node 2
        [0, 1, 0],  # node 3
        [0, 0, 1],  # node 4
        [1, 0, 1],  # node 5
        [1, 1, 1],  # node 6
        [0, 1, 1],  # node 7
    ],
    dtype=float,
)

E, NU = 210e9, 0.3          # steel (Pa, dimensionless)
D = isotropic_D(E, NU)


# ---------------------------------------------------------------------------
# 1. Shape function algebra
# ---------------------------------------------------------------------------


def test_partition_of_unity():
    """SUM(N_i) = 1 at any point (required for rigid-body completeness)."""
    test_points = [(0, 0, 0), (0.5, -0.3, 0.7), (-1, -1, -1), (1, 1, 1), (0, 0.5, -0.5)]
    for pt in test_points:
        N, _ = shape_functions(*pt)
        assert abs(N.sum() - 1.0) < 1e-14, f"Sum = {N.sum()} at {pt}"


def test_kronecker_delta():
    """N_i = 1 at node i, N_i = 0 at all other nodes j != i."""
    node_nat = [
        (-1, -1, -1), (+1, -1, -1), (+1, +1, -1), (-1, +1, -1),
        (-1, -1, +1), (+1, -1, +1), (+1, +1, +1), (-1, +1, +1),
    ]
    for i, pt in enumerate(node_nat):
        N, _ = shape_functions(*pt)
        for j in range(8):
            expected = 1.0 if j == i else 0.0
            assert abs(N[j] - expected) < 1e-14, (
                f"N_{j} at node {i}: expected {expected}, got {N[j]:.3e}"
            )


# ---------------------------------------------------------------------------
# 2. Jacobian for unit cube
# ---------------------------------------------------------------------------


def test_jacobian_unit_cube():
    """
    Unit cube maps [-1,1]^3 -> [0,1]^3 via x = (1+xi)/2.
    Therefore J = 0.5 * I_3 everywhere, det(J) = 0.125 = (0.5)^3.
    """
    _, dN_dnat = shape_functions(0.0, 0.0, 0.0)   # centroid; J is same everywhere for cube
    J, detJ, Jinv = jacobian(dN_dnat, CUBE_COORDS)
    np.testing.assert_allclose(J,    0.5 * np.eye(3), atol=1e-14, err_msg="J wrong")
    np.testing.assert_allclose(Jinv, 2.0 * np.eye(3), atol=1e-14, err_msg="Jinv wrong")
    assert abs(detJ - 0.125) < 1e-14, f"det(J) = {detJ}, expected 0.125"


# ---------------------------------------------------------------------------
# 3. Stiffness matrix properties
# ---------------------------------------------------------------------------


def test_stiffness_symmetry():
    """K_e = K_e^T (Galerkin symmetry from B^T D B with symmetric D)."""
    K_e = stiffness_matrix(CUBE_COORDS, D)
    np.testing.assert_allclose(K_e, K_e.T, atol=1e-8, err_msg="K_e not symmetric")


def test_stiffness_rigid_body_modes():
    """
    A free (unconstrained) 3D solid has exactly 6 rigid-body modes
    (3 translations + 3 rotations).  K_e must have exactly 6 eigenvalues
    that are effectively zero and 18 that are strictly positive.

    Counting the wrong number of zero eigenvalues is a reliable indicator
    of an error in B (e.g., wrong shear row, sign flip).
    """
    K_e     = stiffness_matrix(CUBE_COORDS, D)
    eigvals = np.linalg.eigvalsh(K_e)           # sorted ascending
    tol     = 1e-8 * eigvals[-1]                # relative to max eigenvalue
    n_zero  = int(np.sum(eigvals < tol))
    assert n_zero == 6, (
        f"Expected 6 zero eigenvalues (rigid-body modes), found {n_zero}.\n"
        f"  Smallest 8 eigenvalues: {eigvals[:8]}\n"
        f"  Threshold: {tol:.3e}"
    )
    assert np.all(eigvals[6:] > 0), (
        "Non-rigid-body eigenvalues must all be positive (positive semi-definiteness)"
    )


# ---------------------------------------------------------------------------
# 4. Uniaxial tension -- primary analytical validation
# ---------------------------------------------------------------------------


def _build_uniaxial_system(F_total=1000.0):
    """
    Unit cube under z-direction tension.

    Boundary conditions are chosen to be kinematically CONSISTENT with the
    exact uniaxial-tension displacement field:
      ux = -nu * eps * x
      uy = -nu * eps * y
      uz =       eps * z       where eps = F / (E * A) = F / E  (unit cube)

    At every constrained DOF, the exact solution value is zero, so no
    spurious lateral restraint is introduced.  This allows free Poisson
    contraction at ALL nodes and lets us verify both uz and the lateral
    contraction to machine precision.

    Constraints (8 total; 6 rigid-body modes removed, 2 redundant but consistent):
      node 0 (0,0,0): ux=0, uy=0, uz=0  -- corner pin
      node 1 (1,0,0): uy=0, uz=0        -- uy consistent: y=0 -> -nu*eps*0=0
      node 2 (1,1,0): uz=0
      node 3 (0,1,0): ux=0, uz=0        -- ux consistent: x=0 -> -nu*eps*0=0
    """
    K_e = stiffness_matrix(CUBE_COORDS, D)

    f = np.zeros(24)
    for node in [4, 5, 6, 7]:               # top face nodes
        f[node * 3 + 2] = F_total / 4.0     # z-force, distributed equally

    constrained = [
        0*3+0, 0*3+1, 0*3+2,   # node 0: ux, uy, uz
        1*3+1, 1*3+2,           # node 1: uy, uz
        2*3+2,                  # node 2: uz
        3*3+0, 3*3+2,           # node 3: ux, uz
    ]
    K_mod, f_mod = apply_bcs(K_e, f, constrained)
    u = solve_linear(K_mod, f_mod)
    return u


def test_uniaxial_z_displacement():
    """
    Top-face uz must equal F*L/(E*A) = F/E for unit cube (L = A = 1).

    This is the fundamental patch test for the element: if the shape functions
    and B-matrix are correct, a linear displacement state is reproduced exactly.
    Tolerance is near machine precision (rtol=1e-10).
    """
    F_total      = 1000.0
    u            = _build_uniaxial_system(F_total)
    uz_analytical = F_total / E             # = F*L/(E*A) for unit cube
    uz_fea        = np.array([u[n*3+2] for n in [4, 5, 6, 7]])

    np.testing.assert_allclose(
        uz_fea, uz_analytical, rtol=1e-10,
        err_msg=f"uz_top FEA={uz_fea.mean():.6e}, analytical={uz_analytical:.6e}",
    )


def test_uniaxial_poisson_contraction():
    """
    Lateral displacements must satisfy Poisson's ratio:
      ux at x=1 nodes = -nu * eps = -nu * F/E
      uy at y=1 nodes = -nu * eps = -nu * F/E

    Uses the same kinematically consistent BCs that allow free lateral movement.
    """
    F_total  = 1000.0
    u        = _build_uniaxial_system(F_total)
    eps_zz   = F_total / E
    expected = -NU * eps_zz

    # x=1 top nodes: 5(1,0,1) and 6(1,1,1) -- free in x
    ux_x1 = np.array([u[5*3+0], u[6*3+0]])
    # y=1 top nodes: 6(1,1,1) and 7(0,1,1) -- free in y
    uy_y1 = np.array([u[6*3+1], u[7*3+1]])

    np.testing.assert_allclose(
        ux_x1, expected, rtol=1e-10,
        err_msg=f"Poisson ux (x=1 top): FEA={ux_x1}, expected={expected:.6e}",
    )
    np.testing.assert_allclose(
        uy_y1, expected, rtol=1e-10,
        err_msg=f"Poisson uy (y=1 top): FEA={uy_y1}, expected={expected:.6e}",
    )


def test_uniaxial_stress():
    """
    Centroid stress must be:
      szz = F/A = F_total       (unit cube, A=1)
      sxx = syy = txy = tyz = txz = 0

    This confirms D and the B-to-stress computation are correct.
    """
    F_total = 1000.0
    u       = _build_uniaxial_system(F_total)
    sigma   = stress_at_point(0.0, 0.0, 0.0, CUBE_COORDS, D, u)

    # Tolerance: machine epsilon * E ~ 210e9 * 1e-15 ~ 2e-4, so 1e-3 is safe
    assert abs(sigma[2] - F_total) < 1e-3, f"szz = {sigma[2]:.6e}, expected {F_total}"
    for idx, name in zip([0, 1, 3, 4, 5], ["sxx", "syy", "txy", "tyz", "txz"]):
        assert abs(sigma[idx]) < 1e-3, f"{name} = {sigma[idx]:.4e}, expected ~0"
