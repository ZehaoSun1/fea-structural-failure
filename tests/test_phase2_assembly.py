"""
Phase 2 tests: mesh generation, global assembly, sparse BCs, and cantilever validation.

Test hierarchy:
  1. Mesh geometry (node counts, element counts, boundary coordinates)
  2. Single-element assembly reproduces Phase 1 K_e exactly
  3. Global K symmetry and positive definiteness after BCs
  4. Cantilever deflection converges toward Euler-Bernoulli from below (locking)
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.assembly import build_hex_mesh, assemble_global_K
from src.element_h8 import stiffness_matrix as elem_stiffness, stiffness_matrix_q6
from src.material import isotropic_D
from src.solver import apply_bcs_sparse, solve_sparse


E, NU = 210e9, 0.3
D = isotropic_D(E, NU)


# ---------------------------------------------------------------------------
# 1. Mesh geometry
# ---------------------------------------------------------------------------

def test_mesh_node_count():
    """Structured grid must have (nx+1)*(ny+1)*(nz+1) nodes."""
    for nx, ny, nz in [(2, 1, 1), (3, 2, 4), (5, 5, 5)]:
        nodes, _ = build_hex_mesh(nx, ny, nz, 1.0, 1.0, 1.0)
        expected = (nx+1) * (ny+1) * (nz+1)
        assert nodes.shape == (expected, 3), (
            f"({nx},{ny},{nz}): expected {expected} nodes, got {nodes.shape[0]}"
        )


def test_mesh_element_count():
    """Total elements must equal nx*ny*nz."""
    for nx, ny, nz in [(2, 1, 1), (3, 2, 4)]:
        _, elements = build_hex_mesh(nx, ny, nz, 1.0, 1.0, 1.0)
        assert elements.shape == (nx*ny*nz, 8), (
            f"Expected {nx*ny*nz} elements, got {elements.shape[0]}"
        )


def test_mesh_corner_coordinates():
    """Check all eight domain corners are present in the node list."""
    nodes, _ = build_hex_mesh(3, 2, 4, 2.0, 1.5, 3.0)
    corners = [
        [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, 0.0], [2.0, 1.5, 0.0],
        [0.0, 0.0, 3.0], [2.0, 0.0, 3.0], [0.0, 1.5, 3.0], [2.0, 1.5, 3.0],
    ]
    for c in corners:
        dists = np.linalg.norm(nodes - c, axis=1)
        assert dists.min() < 1e-12, f"Corner {c} not found in nodes"


def test_mesh_node_spacing():
    """All elements must be regular rectangles (uniform dx, dy, dz)."""
    nx, ny, nz = 4, 2, 3
    Lx, Ly, Lz = 2.0, 1.0, 1.5
    nodes, elements = build_hex_mesh(nx, ny, nz, Lx, Ly, Lz)
    dx, dy, dz = Lx/nx, Ly/ny, Lz/nz
    for conn in elements:
        coords = nodes[conn]
        lx = coords[1, 0] - coords[0, 0]
        ly = coords[3, 1] - coords[0, 1]
        lz = coords[4, 2] - coords[0, 2]
        assert abs(lx - dx) < 1e-12, f"dx wrong: {lx} vs {dx}"
        assert abs(ly - dy) < 1e-12, f"dy wrong: {ly} vs {dy}"
        assert abs(lz - dz) < 1e-12, f"dz wrong: {lz} vs {dz}"


# ---------------------------------------------------------------------------
# 2. Single-element assembly reproduces Phase 1 K_e
# ---------------------------------------------------------------------------

def test_single_element_assembly_matches_phase1():  # uses use_q6=False explicitly
    """
    A 1×1×1 mesh with one element must produce a global K identical to K_e
    after accounting for the DOF permutation between mesh node numbering and
    element local-node ordering.

    Mesh node indices differ from element_h8 local-node order because the mesh
    uses (ix, iy, iz) as coordinates with ix-fastest flattening, so global node
    2 has coords (0,1,0) while element_h8 local node 2 has coords (1,1,0).
    The element connectivity 'conn' carries the correct mapping; we verify by
    scattering K_e through the gdof permutation and comparing to K_global.
    """
    nodes, elements = build_hex_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    K_global = assemble_global_K(nodes, elements, D, use_q6=False)

    conn = elements[0]                              # global node indices for the single element
    K_e  = elem_stiffness(nodes[conn], D)           # K_e with nodes in element_h8 order

    # Build global DOF indices: local DOF 3i+d → global DOF 3*conn[i]+d
    gdof = np.array([3*conn[i] + d for i in range(8) for d in range(3)])

    # Scatter K_e into a 24×24 dense matrix using the gdof permutation
    K_expected = np.zeros((24, 24))
    for li in range(24):
        for lj in range(24):
            K_expected[gdof[li], gdof[lj]] = K_e[li, lj]

    np.testing.assert_allclose(
        K_global.toarray(), K_expected, atol=1e-6,
        err_msg="Single-element assembly does not match permuted K_e"
    )


# ---------------------------------------------------------------------------
# 3. Global K symmetry
# ---------------------------------------------------------------------------

def test_global_K_symmetry():  # tests H8; Q6 symmetry is in test_q6_* below
    """
    K_global must be symmetric (Galerkin property preserved under assembly).

    K_e is symmetric, and the scatter operation maps K_e[i,j] → K[gdof_i, gdof_j]
    and K_e[j,i] → K[gdof_j, gdof_i].  Because K_e[i,j] == K_e[j,i] these pairs
    are equal, so K_global is symmetric.  Asymmetry only arises from floating-point
    rounding, so we check relative to the largest entry.
    """
    nodes, elements = build_hex_mesh(3, 2, 2, 1.0, 0.2, 0.2)
    K = assemble_global_K(nodes, elements, D, use_q6=False)
    diff = K - K.T
    max_asym = np.abs(diff).max() if diff.data.size > 0 else 0.0
    max_K    = np.abs(K).max()
    rel_asym = max_asym / max_K
    assert rel_asym < 1e-12, (
        f"K_global not symmetric; relative asymmetry = {rel_asym:.3e}"
    )


# ---------------------------------------------------------------------------
# 4. Cantilever beam: Euler-Bernoulli convergence
# ---------------------------------------------------------------------------

def _cantilever_tip_deflection(nx, ny, nz, L=1.0, b=0.1, h=0.1, P=10000.0, use_q6=False):
    """
    Solve cantilever beam (x-axis, fixed at x=0, tip load P in -z at x=L).
    Returns FEA tip deflection (mean uz at x=L nodes, positive downward = negative z).

    Euler-Bernoulli reference: delta = P*L^3 / (3*E*I),  I = b*h^3/12
    """
    nodes, elements = build_hex_mesh(nx, ny, nz, L, b, h)
    K = assemble_global_K(nodes, elements, D, use_q6=use_q6)
    n_dof = 3 * nodes.shape[0]
    f = np.zeros(n_dof)

    # Tip nodes: x ≈ L
    tip_mask = np.abs(nodes[:, 0] - L) < 1e-12 * L + 1e-14
    tip_node_ids = np.where(tip_mask)[0]
    # Distribute total load P in -z direction equally to all tip nodes
    for nid in tip_node_ids:
        f[3*nid + 2] = -P / len(tip_node_ids)

    # Fix all DOFs at x=0 (clamped root)
    root_mask = np.abs(nodes[:, 0]) < 1e-14
    constrained = []
    for nid in np.where(root_mask)[0]:
        constrained += [3*nid, 3*nid+1, 3*nid+2]

    K_mod, f_mod = apply_bcs_sparse(K, f, constrained)
    u = solve_sparse(K_mod, f_mod)

    uz_tip = u[3*tip_node_ids + 2]
    return float(np.mean(uz_tip))   # negative = downward


def _euler_bernoulli_tip(L=1.0, b=0.1, h=0.1, P=10000.0):
    """Euler-Bernoulli cantilever tip deflection (positive = downward magnitude)."""
    I = b * h**3 / 12          # second moment of area about y-axis (bending in z)
    return P * L**3 / (3 * E * I)


def test_cantilever_fea_below_analytical():
    """
    H8 with full 2×2×2 Gauss integration locks in bending, so FEA deflection
    must be smaller in magnitude than Euler-Bernoulli (element is too stiff).
    Check on a coarse mesh where locking is most pronounced.
    """
    fea  = _cantilever_tip_deflection(nx=4, ny=1, nz=1)   # coarse, severe locking
    anal = _euler_bernoulli_tip()
    assert fea < 0, "Tip should deflect in -z direction"
    assert abs(fea) < anal, (
        f"FEA ({abs(fea):.4e} m) must be < analytical ({anal:.4e} m) due to shear locking"
    )


def test_cantilever_convergence():
    """
    Error must monotonically decrease as mesh refines.
    Tests a sequence of meshes with increasing nx (elements along beam length).
    Verifies convergence even under shear locking (rate may be low but trend must hold).
    """
    anal  = _euler_bernoulli_tip()
    errors = []
    for nx in [2, 4, 8, 16]:
        fea = _cantilever_tip_deflection(nx=nx, ny=1, nz=2)
        err = abs(abs(fea) - anal) / anal
        errors.append(err)

    for i in range(len(errors) - 1):
        assert errors[i+1] < errors[i], (
            f"Error did not decrease from nx={2**i*2} to nx={2**(i+1)*2}: "
            f"{errors[i]:.4f} -> {errors[i+1]:.4f}"
        )


def test_cantilever_fine_mesh_accuracy():
    """
    A reasonably fine mesh (16x2x2 = 64 elements) should recover > 50% of the
    Euler-Bernoulli deflection.  Even with locking, heavy refinement should
    approach the analytical result.
    """
    fea  = _cantilever_tip_deflection(nx=16, ny=2, nz=2)
    anal = _euler_bernoulli_tip()
    ratio = abs(fea) / anal
    assert ratio > 0.50, (
        f"Fine-mesh FEA ({abs(fea):.4e} m) is < 50% of analytical ({anal:.4e} m); "
        f"ratio = {ratio:.3f}. Assembly or BC bug suspected."
    )


# ---------------------------------------------------------------------------
# Q6 incompatible-modes tests (Phase 2b)
# ---------------------------------------------------------------------------

def test_q6_symmetry():
    """Condensed Q6 K_e must be symmetric (condensation preserves Galerkin symmetry)."""
    CUBE = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
    ], dtype=float)
    K = stiffness_matrix_q6(CUBE, D)
    np.testing.assert_allclose(K, K.T, atol=1e-6, err_msg="Q6 K not symmetric")


def test_q6_rigid_body_modes():
    """Condensed Q6 must still have exactly 6 zero eigenvalues (rigid-body modes)."""
    CUBE = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
    ], dtype=float)
    K    = stiffness_matrix_q6(CUBE, D)
    eigs = np.linalg.eigvalsh(K)
    tol  = 1e-8 * eigs[-1]
    n_zero = int(np.sum(eigs < tol))
    assert n_zero == 6, (
        f"Q6 element has {n_zero} near-zero eigenvalues, expected 6 rigid-body modes"
    )


def test_q6_patch_test_uniaxial():
    """
    Q6 must reproduce uniaxial tension exactly (linear exact solution).
    Incompatible DOFs should condense to zero for a linear displacement field,
    so Q6 and H8 give identical results on this test (patch test).
    """
    from src.element_h8 import stiffness_matrix, stress_at_point
    from src.solver import apply_bcs, solve_linear

    CUBE = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
    ], dtype=float)
    F = 1000.0

    def _solve(K_e):
        f = np.zeros(24)
        for node in [4, 5, 6, 7]:
            f[node*3+2] = F / 4.0
        constrained = [0,1,2, 4,5, 8, 9,11]
        K_mod, f_mod = apply_bcs(K_e, f, constrained)
        return solve_linear(K_mod, f_mod)

    u_h8 = _solve(stiffness_matrix(CUBE, D))
    u_q6 = _solve(stiffness_matrix_q6(CUBE, D))

    # Displacements are ~F/E ~ 5e-9 m; allow absolute tolerance of 1e-15
    # (rtol alone fails on the constrained zero DOFs where rounding is at 1e-24)
    np.testing.assert_allclose(u_q6, u_h8, atol=1e-15,
        err_msg="Q6 and H8 must agree on linear (patch-test) displacement field")


def test_q6_cantilever_beats_h8():
    """Q6 must give smaller error than H8 on the same coarse bending mesh."""
    anal  = _euler_bernoulli_tip()
    fea_h8 = _cantilever_tip_deflection(nx=4, ny=1, nz=2, use_q6=False)
    fea_q6 = _cantilever_tip_deflection(nx=4, ny=1, nz=2, use_q6=True)
    err_h8 = abs(abs(fea_h8) - anal) / anal
    err_q6 = abs(abs(fea_q6) - anal) / anal
    assert err_q6 < err_h8, (
        f"Q6 error ({err_q6:.4f}) must be < H8 error ({err_h8:.4f}) for bending mesh"
    )


def test_q6_cantilever_fine_mesh_accuracy():
    """
    Q6 at 32x1x2 must recover > 98% of Euler-Bernoulli deflection.
    H8 recovers only ~90.8% at the same mesh; Q6 should be near-exact.
    """
    fea  = _cantilever_tip_deflection(nx=32, ny=1, nz=2, use_q6=True)
    anal = _euler_bernoulli_tip()
    ratio = abs(fea) / anal
    assert ratio > 0.98, (
        f"Q6 fine-mesh ratio = {ratio:.4f}; expected > 0.98. "
        f"Incompatible-modes condensation may be wrong."
    )
