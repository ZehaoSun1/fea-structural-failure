"""
Phase 3 mesh quality tests for the cylindrical body tube.

Tests
-----
1. Node and element counts match expected formula
2. All nodes at correct radii (R_i inner wall, R_o outer wall)
3. Axial coordinate range [0, L]
4. Circumferential periodicity: first and last theta-ring are different nodes
   (the wrap uses modulo, NOT duplicate nodes)
5. Positive Jacobian determinant at all 8 Gauss points of every element
   (confirms element winding is not inverted)
6. Total mesh volume matches analytical annular cylinder formula to within 1%
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mesh import build_cylinder_mesh
from src.element_h8 import shape_functions, jacobian, _GP, _GW


# Reference geometry — rocket-sim validated vehicle (54mm OD body tube)
R_O = 0.027     # outer radius (m)  — 54mm OD from rocket-sim ref_diameter
T   = 0.002     # wall thickness (m)
L   = 0.500     # length (m)
NTH = 36        # circumferential elements
NZ  = 20        # axial elements
NT  = 1         # radial elements (through wall)

R_I = R_O - T   # inner radius


def _make_mesh():
    return build_cylinder_mesh(R_O, T, L, NTH, NZ, NT)


# ---------------------------------------------------------------------------
# 1. Counts
# ---------------------------------------------------------------------------

def test_node_count():
    nodes, _ = _make_mesh()
    expected = (NZ + 1) * (NT + 1) * NTH
    assert nodes.shape == (expected, 3), (
        f"Expected {expected} nodes, got {nodes.shape[0]}"
    )


def test_element_count():
    _, elements = _make_mesh()
    expected = NZ * NT * NTH
    assert elements.shape == (expected, 8), (
        f"Expected {expected} elements, got {elements.shape[0]}"
    )


# ---------------------------------------------------------------------------
# 2. Radii of boundary nodes
# ---------------------------------------------------------------------------

def test_inner_wall_radius():
    """Nodes on the inner wall (ir=0) must all lie at radius R_i."""
    nodes, _ = _make_mesh()
    r_all = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)
    r_min = r_all.min()
    assert abs(r_min - R_I) < 1e-12, (
        f"Min radius = {r_min:.6e}, expected R_i = {R_I:.6e}"
    )


def test_outer_wall_radius():
    """Nodes on the outer wall (ir=nt) must all lie at radius R_o."""
    nodes, _ = _make_mesh()
    r_all = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)
    r_max = r_all.max()
    assert abs(r_max - R_O) < 1e-12, (
        f"Max radius = {r_max:.6e}, expected R_o = {R_O:.6e}"
    )


def test_all_radii_in_wall():
    """All node radii must lie within [R_i, R_o] (no nodes outside the wall)."""
    nodes, _ = _make_mesh()
    r_all = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)
    assert r_all.min() >= R_I - 1e-12
    assert r_all.max() <= R_O + 1e-12


# ---------------------------------------------------------------------------
# 3. Axial range
# ---------------------------------------------------------------------------

def test_axial_range():
    """z coordinates must span exactly [0, L]."""
    nodes, _ = _make_mesh()
    assert abs(nodes[:, 2].min()) < 1e-12
    assert abs(nodes[:, 2].max() - L) < 1e-12


# ---------------------------------------------------------------------------
# 4. Periodicity: no duplicate nodes at the seam
# ---------------------------------------------------------------------------

def test_no_duplicate_nodes():
    """
    The wrap-around is implemented with modulo arithmetic in the index formula,
    so the last theta-step connects back to the FIRST nodes (index 0), not to
    a duplicate set at theta=2pi.  Verify no two nodes are co-located.
    """
    nodes, _ = _make_mesh()
    # Check that all nodes are unique (no duplicates within numerical tolerance)
    # Use a coarser tolerance than floating-point since valid mesh spacing is ~mm
    for i in range(len(nodes)):
        dists = np.linalg.norm(nodes[i+1:] - nodes[i], axis=1)
        assert dists.min() > 1e-6 if len(dists) > 0 else True, (
            f"Duplicate node found near index {i}"
        )


# ---------------------------------------------------------------------------
# 5. Positive Jacobian at all Gauss points
# ---------------------------------------------------------------------------

def test_positive_jacobian():
    """
    det(J) > 0 at all 8 Gauss points of every element.
    A negative det(J) means the element is inverted (bad node winding).
    Zero det(J) means the element has zero volume (degenerate).
    """
    nodes, elements = _make_mesh()
    min_detJ = np.inf
    for conn in elements:
        coords = nodes[conn]
        for wi, xi in zip(_GW, _GP):
            for wj, eta in zip(_GW, _GP):
                for wk, zeta in zip(_GW, _GP):
                    _, dN = shape_functions(xi, eta, zeta)
                    _, detJ, _ = jacobian(dN, coords)
                    min_detJ = min(min_detJ, detJ)

    assert min_detJ > 0, (
        f"Inverted or degenerate element detected: min det(J) = {min_detJ:.4e}"
    )


# ---------------------------------------------------------------------------
# 6. Total mesh volume
# ---------------------------------------------------------------------------

def test_mesh_volume():
    """
    Sum of element volumes (via Gauss quadrature on det(J)) must match
    the analytical annular cylinder volume pi*(R_o^2 - R_i^2)*L within 1%.

    The Gauss quadrature is exact for regular parallelpiped elements; for
    slightly curved cylindrical elements the error is O((Delta_theta)^2)
    which is well under 1% for n_theta=36.
    """
    nodes, elements = _make_mesh()
    vol_fea = 0.0
    for conn in elements:
        coords = nodes[conn]
        for wi, xi in zip(_GW, _GP):
            for wj, eta in zip(_GW, _GP):
                for wk, zeta in zip(_GW, _GP):
                    _, dN = shape_functions(xi, eta, zeta)
                    _, detJ, _ = jacobian(dN, coords)
                    vol_fea += wi * wj * wk * detJ

    vol_anal = np.pi * (R_O**2 - R_I**2) * L
    rel_err  = abs(vol_fea - vol_anal) / vol_anal
    assert rel_err < 0.01, (
        f"Mesh volume {vol_fea:.6e} m^3, analytical {vol_anal:.6e} m^3, "
        f"relative error {rel_err:.4f} (> 1%)"
    )
