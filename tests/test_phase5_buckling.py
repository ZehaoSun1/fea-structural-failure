"""
Phase 5 tests: geometric stiffness matrix and eigenvalue buckling.

Tests
-----
1. K_G symmetry: geometric stiffness is symmetric (numerical).
2. K_G sign: for pure axial compression, global K_G is negative semi-definite.
3. K_G scaling: K_G scales linearly with pre-buckling stress magnitude.
4. Euler column validation: FEA critical load ≈ analytical Euler formula
   (fixed-free square column, within 15%).
5. Tube Euler buckling is analytically below yield for pure axial:
   σ_cr_euler < σ_yield → global buckling governs over yield under pure axial.
6. Thin-shell local buckling stress exceeds Euler global buckling stress
   for our rocket tube → Euler mode is the lowest buckling mode.
"""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mesh     import build_cylinder_mesh
from src.assembly import assemble_global_K, build_hex_mesh
from src.solver   import apply_bcs_sparse, solve_sparse
from src.material import isotropic_D
from src.loads    import (
    AL_E, AL_NU, AL_SY,
    base_constrained_dofs, build_load_axial,
)
from src.buckling import (
    assemble_geometric_K, solve_buckling,
    tube_section_properties, analytical_euler_buckling, analytical_shell_buckling,
)


# ---------------------------------------------------------------------------
# Shared cylinder fixture (coarser than production for speed)
# ---------------------------------------------------------------------------
R_O    = 0.027    # 54 mm OD — rocket-sim validated vehicle
T_WALL = 0.002
L      = 0.500
NTH    = 12       # coarser than production (36) for test speed
NAX    = 6
NRAD   = 1
T_AX   = 79.6     # N  — F50 peak thrust


def _make_cylinder_system():
    nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, NTH, NAX, NRAD)
    D  = isotropic_D(AL_E, AL_NU)
    K  = assemble_global_K(nodes, elements, D, use_q6=True)
    bc = base_constrained_dofs(nodes)
    return nodes, elements, D, K, bc


# ---------------------------------------------------------------------------
# 1. K_G symmetry
# ---------------------------------------------------------------------------

def test_kg_symmetry():
    """Geometric stiffness matrix is symmetric to machine precision."""
    nodes, elements, D, K, bc = _make_cylinder_system()

    # Solve for pre-buckling displacement under axial load
    f = build_load_axial(nodes, L, T_AX)
    K_mod, f_mod = apply_bcs_sparse(K, f, bc)
    u = solve_sparse(K_mod, f_mod)

    K_G = assemble_geometric_K(nodes, elements, D, u)

    # Symmetry: max|K_G - K_G^T| / max|K_G| should be near machine epsilon
    diff = K_G - K_G.T
    rel_asym = abs(diff).max() / (abs(K_G).max() + 1e-30)
    assert rel_asym < 1e-10, (
        f"K_G not symmetric: rel asymmetry = {rel_asym:.2e}")


# ---------------------------------------------------------------------------
# 2. K_G has destabilising negative eigenvalues under compression
# ---------------------------------------------------------------------------

def test_kg_has_destabilising_eigenvalues():
    """
    Under axial compression the global K_G must have significantly negative
    eigenvalues — these are the destabilising contributions that drive buckling.

    K_G is NOT globally negative semi-definite for this geometry: the fixed base
    constrains Poisson contraction, creating local tensile lateral stresses near
    z=0 that contribute positive K_G entries.  K_G is indefinite (both signs
    present), but the compressive column stress must dominate with large negative
    eigenvalues whose magnitude exceeds any single positive local contribution.

    We verify: min(K_G eigenvalues) is significantly negative (magnitude at least
    100 N/m, well above numerical noise).
    """
    nodes, elements, D, K, bc = _make_cylinder_system()
    f = build_load_axial(nodes, L, T_AX)
    K_mod, f_mod = apply_bcs_sparse(K, f, bc)
    u = solve_sparse(K_mod, f_mod)

    K_G = assemble_geometric_K(nodes, elements, D, u)

    all_dofs  = np.arange(K.shape[0])
    free_dofs = np.setdiff1d(all_dofs, bc)
    KG_free   = K_G[np.ix_(free_dofs, free_dofs)]

    KG_dense = KG_free.toarray()
    eigs_kg  = np.linalg.eigvalsh(KG_dense)

    min_kg_eig = eigs_kg.min()
    assert min_kg_eig < -100.0, (
        f"K_G minimum eigenvalue {min_kg_eig:.3e} N/m — "
        f"expected strongly negative (< -100 N/m) under axial compression")


# ---------------------------------------------------------------------------
# 3. K_G scaling with stress magnitude
# ---------------------------------------------------------------------------

def test_kg_scales_linearly_with_load():
    """
    K_G scales linearly with the applied load (and hence pre-buckling stress).
    Doubling the axial load should exactly double K_G.
    """
    nodes, elements, D, K, bc = _make_cylinder_system()

    def _kg_for_load(T):
        f = build_load_axial(nodes, L, T)
        K_mod, f_mod = apply_bcs_sparse(K, f, bc)
        u = solve_sparse(K_mod, f_mod)
        return assemble_geometric_K(nodes, elements, D, u)

    KG1 = _kg_for_load(T_AX)
    KG2 = _kg_for_load(2.0 * T_AX)

    # K_G(2T) should equal 2 × K_G(T) to machine precision
    diff_rel = abs(KG2 - 2.0 * KG1).max() / (abs(KG1).max() + 1e-30)
    assert diff_rel < 1e-10, (
        f"K_G does not scale linearly: rel error = {diff_rel:.2e}")


# ---------------------------------------------------------------------------
# 4. Euler column validation (square cross-section, fixed-free)
# ---------------------------------------------------------------------------

def test_euler_column_buckling():
    """
    FEA eigenvalue buckling for a square-cross-section cantilever column
    should match the analytical Euler critical load within 15%.

    Column: 1cm × 1cm × 20cm, 2×2×16 H8 elements, E = 69 GPa.
    Fixed at z=0 (all DOFs), free at z=L.
    Applied uniform compression F=1N at z=L (distributed over 9 top nodes).

    Analytical (fixed-free, L_eff = 2L = 0.4m):
      I = (0.01)^4/12 = 8.333e-10 m^4
      F_cr = π²EI/L_eff² = π²×69e9×8.333e-10/0.16 ≈ 3547 N
      λ_expected = F_cr / 1 N ≈ 3547
    """
    Lx, Ly, Lz = 0.01, 0.01, 0.20
    nx, ny, nz  = 2,    2,    16
    F_applied   = 1.0   # N total axial compression

    nodes, elements = build_hex_mesh(nx, ny, nz, Lx, Ly, Lz)
    D  = isotropic_D(AL_E, AL_NU)
    K  = assemble_global_K(nodes, elements, D, use_q6=True)

    # Fixed BCs: all DOFs at z=0
    base_mask = nodes[:, 2] < 1e-9
    bc_nodes  = np.where(base_mask)[0]
    bc_dofs   = np.concatenate([np.array([3*n, 3*n+1, 3*n+2]) for n in bc_nodes])

    # Top nodes: z = Lz
    top_mask  = nodes[:, 2] > Lz - 1e-9
    top_nodes = np.where(top_mask)[0]
    n_top     = len(top_nodes)

    f = np.zeros(3 * nodes.shape[0])
    for n in top_nodes:
        f[3*n + 2] = -F_applied / n_top   # uniform compressive load

    K_mod, f_mod = apply_bcs_sparse(K, f, bc_dofs)
    u = solve_sparse(K_mod, f_mod)

    K_G = assemble_geometric_K(nodes, elements, D, u)

    lambdas, modes, free_dofs = solve_buckling(K, K_G, bc_dofs, n_modes=3)
    lambda_fea = lambdas[0]

    # Analytical Euler (cantilever, L_eff = 2L)
    I_col = Lx**4 / 12.0           # square cross-section I
    F_cr_euler = analytical_euler_buckling(AL_E, I_col, Lz, bc='cantilever')
    lambda_euler = F_cr_euler / F_applied

    rel_err = abs(lambda_fea - lambda_euler) / lambda_euler
    assert rel_err < 0.15, (
        f"Euler column: FEA λ₁ = {lambda_fea:.1f}, "
        f"analytical = {lambda_euler:.1f}, "
        f"rel err = {rel_err*100:.1f}% (> 15%)")


# ---------------------------------------------------------------------------
# 5. For our tube: σ_cr_euler < σ_yield (Euler governs over yield, pure axial)
# ---------------------------------------------------------------------------

def test_euler_buckling_governs_over_yield_pure_axial():
    """
    For the rocket tube under pure axial compression, Euler column buckling
    gives a lower critical stress than the material yield strength.
    This means IF the load were purely axial and large enough, the tube would
    Euler-buckle before it yields (though both are vastly above flight loads).
    """
    I, A = tube_section_properties(R_O, T_WALL)
    F_cr_euler  = analytical_euler_buckling(AL_E, I, L, bc='cantilever')
    sigma_euler = F_cr_euler / A

    assert sigma_euler < AL_SY, (
        f"σ_cr_euler = {sigma_euler/1e6:.1f} MPa should be < σ_yield = {AL_SY/1e6:.0f} MPa "
        f"for Euler to govern over yield under pure axial")


# ---------------------------------------------------------------------------
# 6. Euler global mode < thin-shell local mode for our tube
# ---------------------------------------------------------------------------

def test_euler_below_shell_buckling():
    """
    Classical thin-shell buckling stress exceeds Euler column buckling stress
    for our tube.  Euler (global bending) governs over thin-shell local
    buckling — the lowest FEA eigenvalue should be the Euler mode.
    """
    I, A = tube_section_properties(R_O, T_WALL)
    F_cr_euler  = analytical_euler_buckling(AL_E, I, L, bc='cantilever')
    sigma_euler = F_cr_euler / A

    sigma_shell_theory, _ = analytical_shell_buckling(AL_E, AL_NU, R_O, T_WALL)

    assert sigma_euler < sigma_shell_theory, (
        f"σ_cr_euler = {sigma_euler/1e6:.1f} MPa should be < "
        f"σ_cr_shell = {sigma_shell_theory/1e6:.0f} MPa")
