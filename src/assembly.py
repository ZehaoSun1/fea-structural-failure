"""
Global stiffness matrix assembly for multi-element H8 meshes.

Assembly (direct stiffness method):
  For each element e with 8 nodes and 24 DOFs:
    1. Compute element stiffness K_e (24x24)
    2. Map local DOFs to global DOFs via the element's node connectivity
    3. Scatter K_e entries into global K as COO triplets

  Shared nodes accumulate contributions from all adjacent elements -- this is
  the physical meaning of assembly: stiffness from both neighbors acts on a
  shared node, so both contributions appear in the same row/col of K_global.

  Duplicate (row, col) triplets are summed during COO→CSR conversion.
"""

import numpy as np
from scipy.sparse import coo_matrix

from .element_h8 import stiffness_matrix, stiffness_matrix_q6, mass_matrix


def build_hex_mesh(nx, ny, nz, Lx, Ly, Lz):
    """
    Structured regular grid of nx*ny*nz H8 brick elements filling [0,Lx]×[0,Ly]×[0,Lz].

    Node index = iz*(nx+1)*(ny+1) + iy*(nx+1) + ix  (ix fastest, iz slowest)
    Physical:   x = ix*Lx/nx,  y = iy*Ly/ny,  z = iz*Lz/nz

    Element local-node ordering matches element_h8.py (Zienkiewicz convention):
      nodes 0-3: bottom face (zeta=-1, z=iz*dz), CCW from (-x,-y) corner
      nodes 4-7: top    face (zeta=+1, z=(iz+1)*dz), same CCW pattern

    Parameters
    ----------
    nx, ny, nz : int    element counts along x, y, z axes
    Lx, Ly, Lz : float  physical domain extents (m)

    Returns
    -------
    nodes    : (N_nodes, 3) float   physical node coordinates
    elements : (N_elems, 8) int     global node indices per element
    """
    dx, dy, dz = Lx / nx, Ly / ny, Lz / nz
    # Node index strides in flattened (iz, iy, ix) layout
    sx = 1
    sy = nx + 1
    sz = (nx + 1) * (ny + 1)

    # Build node coordinates via meshgrid (iz outermost so stride layout is correct)
    iz_g, iy_g, ix_g = np.mgrid[0:nz+1, 0:ny+1, 0:nx+1]
    nodes = np.column_stack([
        ix_g.ravel() * dx,
        iy_g.ravel() * dy,
        iz_g.ravel() * dz,
    ])

    # Element connectivity
    n_elems = nx * ny * nz
    elements = np.empty((n_elems, 8), dtype=np.int32)
    e = 0
    for ez in range(nz):
        for ey in range(ny):
            for ex in range(nx):
                n0 = ez*sz + ey*sy + ex   # anchor: (ix=ex, iy=ey, iz=ez)
                # Bottom face (zeta=-1): CCW from (-x,-y)
                elements[e, 0] = n0
                elements[e, 1] = n0 + sx
                elements[e, 2] = n0 + sx + sy
                elements[e, 3] = n0 + sy
                # Top face (zeta=+1): same pattern shifted by sz
                elements[e, 4] = n0 + sz
                elements[e, 5] = n0 + sz + sx
                elements[e, 6] = n0 + sz + sx + sy
                elements[e, 7] = n0 + sz + sy
                e += 1

    return nodes, elements


def assemble_global_K(nodes, elements, D, use_q6=True):
    """
    Assemble the global sparse stiffness matrix K (n_dof × n_dof).

    Each element contributes 24*24 = 576 COO triplets.
    Shared-node duplicates are summed automatically during COO→CSR conversion.

    Global DOF mapping: node n → DOFs [3n, 3n+1, 3n+2] = [ux, uy, uz].

    Parameters
    ----------
    nodes    : (N_nodes, 3) float
    elements : (N_elems, 8) int
    D        : (6,6) constitutive matrix
    use_q6   : bool  (default True)
        If True, use the Wilson/Taylor incompatible-modes element (stiffness_matrix_q6),
        which eliminates shear locking in bending-dominated problems.
        If False, use the standard full-integration H8 (stiffness_matrix).

    Returns
    -------
    K : scipy.sparse.csr_matrix  (3*N_nodes × 3*N_nodes)
    """
    n_dof   = 3 * nodes.shape[0]
    n_elems = elements.shape[0]

    # Pre-allocate COO triplet arrays
    rows = np.empty(n_elems * 576, dtype=np.int32)
    cols = np.empty(n_elems * 576, dtype=np.int32)
    vals = np.empty(n_elems * 576, dtype=np.float64)

    elem_fn = stiffness_matrix_q6 if use_q6 else stiffness_matrix

    for e, conn in enumerate(elements):
        K_e = elem_fn(nodes[conn], D)   # (24,24)

        # Local DOF i → global DOF 3*conn[i//3] + (i%3)
        gdof = np.empty(24, dtype=np.int32)
        for i in range(8):
            gdof[3*i:3*i+3] = [3*conn[i], 3*conn[i]+1, 3*conn[i]+2]

        # All (row, col) pairs for this element's 24x24 block
        ii = np.repeat(gdof, 24)   # row: each gdof repeated 24 times
        jj = np.tile(gdof, 24)     # col: gdof tiled 24 times

        sl = slice(e * 576, e * 576 + 576)
        rows[sl] = ii
        cols[sl] = jj
        vals[sl] = K_e.ravel()

    return coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()


def assemble_global_M(nodes, elements, rho):
    """
    Assemble the global sparse consistent mass matrix M (n_dof x n_dof).

    Identical COO scatter-and-sum pattern as assemble_global_K: each
    element contributes a dense 24x24 block (mass_matrix) at the same
    global DOF locations its stiffness block would occupy, and shared-node
    contributions from neighbouring elements are summed automatically
    during COO -> CSR conversion (Phase 7: the inertial counterpart of
    "shared nodes accumulate stiffness from every connected element").

    Parameters
    ----------
    nodes    : (N_nodes, 3) float
    elements : (N_elems, 8) int
    rho      : float  material density (kg/m^3)

    Returns
    -------
    M : scipy.sparse.csr_matrix  (3*N_nodes x 3*N_nodes)
    """
    n_dof   = 3 * nodes.shape[0]
    n_elems = elements.shape[0]

    rows = np.empty(n_elems * 576, dtype=np.int32)
    cols = np.empty(n_elems * 576, dtype=np.int32)
    vals = np.empty(n_elems * 576, dtype=np.float64)

    for e, conn in enumerate(elements):
        M_e = mass_matrix(nodes[conn], rho)   # (24,24)

        gdof = np.empty(24, dtype=np.int32)
        for i in range(8):
            gdof[3*i:3*i+3] = [3*conn[i], 3*conn[i]+1, 3*conn[i]+2]

        ii = np.repeat(gdof, 24)
        jj = np.tile(gdof, 24)

        sl = slice(e * 576, e * 576 + 576)
        rows[sl] = ii
        cols[sl] = jj
        vals[sl] = M_e.ravel()

    return coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
