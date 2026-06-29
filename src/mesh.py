"""
Structured hex mesh generator for a hollow cylinder (thin-walled body tube).

Coordinate system
-----------------
The cylinder axis is along z.  Nodes are parameterised by:
  - iθ : circumferential index,  0 … nθ-1  (wraps: iθ = nθ aliases iθ = 0)
  - ir : radial index,            0 … nt    (0 = inner wall, nt = outer wall)
  - iz : axial index,             0 … nz

Physical coordinates of node (iθ, ir, iz):
  r  = R_i + ir * (t / nt)
  θ  = iθ * 2π / nθ
  x  = r * cos θ
  y  = r * sin θ
  z  = iz * L / nz

Global node index = iz*(nt+1)*nθ + ir*nθ + iθ

Element natural-coordinate mapping
-----------------------------------
The natural directions are assigned as  ξ↔r,  η↔θ,  ζ↔z.
This gives a right-handed local frame (det J > 0) because (e_r × e_θ) = e_z
in cylindrical coordinates.  Mapping ξ↔θ first would be left-handed and
invert all elements.

For element (eθ, er, ez), the H8 local-node ordering is:

  local  natural      physical                      comment
  -----  ---------    ---------                     -------
  0      ξ=-1 η=-1 ζ=-1   (r_er,   θ_eθ,   z_ez  )   inner, θ-low,  z-low
  1      ξ=+1 η=-1 ζ=-1   (r_er+1, θ_eθ,   z_ez  )   outer, θ-low,  z-low  ← r↑ with ξ
  2      ξ=+1 η=+1 ζ=-1   (r_er+1, θ_eθ+1, z_ez  )   outer, θ-high, z-low  ← θ↑ with η
  3      ξ=-1 η=+1 ζ=-1   (r_er,   θ_eθ+1, z_ez  )   inner, θ-high, z-low
  4      ξ=-1 η=-1 ζ=+1   (r_er,   θ_eθ,   z_ez+1)   inner, θ-low,  z-high ← z↑ with ζ
  5      ξ=+1 η=-1 ζ=+1   (r_er+1, θ_eθ,   z_ez+1)
  6      ξ=+1 η=+1 ζ=+1   (r_er+1, θ_eθ+1, z_ez+1)
  7      ξ=-1 η=+1 ζ=+1   (r_er,   θ_eθ+1, z_ez+1)

Right-hand check (at θ=0 for clarity):
  e01 = node1-node0 ≈ (t, 0, 0)            ← radially outward
  e03 = node3-node0 ≈ (0, R_i*Δθ, 0)       ← circumferentially
  e04 = node4-node0 = (0, 0, Δz)           ← axially
  (e01 × e03)·e04 = t·R_i·Δθ·Δz > 0  ✓

Element count choice rationale (for the rocket body tube):
  - nt = 1  : one element through the 2mm wall.  Adding more elements through
               the wall INCREASES the circumferential span:thickness ratio
               (fixed span / smaller thickness), making locking worse.  With Q6
               and nt=1, the through-wall incompatible modes capture local
               bending adequately.
  - nθ = 36 : 10° per element.  Circumferential span = 2π*R_avg/36 ≈ 6.6mm vs
               2mm wall → span:thickness ≈ 3.3:1.  Q6 convergence data shows
               ~3% error at this ratio for local bending; global beam-bending
               error (governed by axial ratio) is <1%.
  - nz = 20 : 25mm elements along the 500mm tube.  Axial span:radius ≈ 0.67:1
               (well inside the Q6 near-exact regime, cf. Phase 2 32x1x2 result).
"""

import numpy as np


def build_cylinder_mesh(R_o, t, L, n_theta, n_axial, n_radial=1):
    """
    Structured H8 hex mesh for a thin-walled hollow cylinder.

    Parameters
    ----------
    R_o      : float   outer radius (m)
    t        : float   wall thickness (m); inner radius R_i = R_o - t
    L        : float   axial length (m)
    n_theta  : int     number of elements in circumferential direction
    n_axial  : int     number of elements along the cylinder axis
    n_radial : int     number of elements through the wall thickness (default 1)

    Returns
    -------
    nodes    : (N_nodes, 3) float   physical node coordinates [x, y, z]
    elements : (N_elems, 8) int     global node indices per element (H8 ordering)

    Mesh statistics
    ---------------
    N_nodes = n_axial+1) * (n_radial+1) * n_theta
    N_elems = n_axial  *  n_radial      * n_theta
    """
    R_i = R_o - t
    nθ, nz, nt = n_theta, n_axial, n_radial

    def _nid(iθ, ir, iz):
        """Global node index; iθ wraps modulo nθ (periodic circumference)."""
        return iz * (nt + 1) * nθ + ir * nθ + (iθ % nθ)

    # Build node coordinates
    n_nodes = (nz + 1) * (nt + 1) * nθ
    nodes   = np.zeros((n_nodes, 3), dtype=np.float64)
    for iz in range(nz + 1):
        z = iz * L / nz
        for ir in range(nt + 1):
            r = R_i + ir * (t / nt)       # r = R_i at ir=0, r = R_o at ir=nt
            for iθ in range(nθ):
                θ = iθ * 2.0 * np.pi / nθ
                nodes[_nid(iθ, ir, iz)] = [r * np.cos(θ), r * np.sin(θ), z]

    # Build element connectivity
    n_elems  = nz * nt * nθ
    elements = np.empty((n_elems, 8), dtype=np.int32)
    e = 0
    for ez in range(nz):
        for er in range(nt):
            for eθ in range(nθ):
                # ξ↔r (radial), η↔θ (circumferential), ζ↔z (axial) → right-handed
                elements[e] = [
                    _nid(eθ,   er,   ez  ),    # 0  ξ=-1 η=-1 ζ=-1  inner θ-low  z-low
                    _nid(eθ,   er+1, ez  ),    # 1  ξ=+1 η=-1 ζ=-1  outer θ-low  z-low
                    _nid(eθ+1, er+1, ez  ),    # 2  ξ=+1 η=+1 ζ=-1  outer θ-high z-low
                    _nid(eθ+1, er,   ez  ),    # 3  ξ=-1 η=+1 ζ=-1  inner θ-high z-low
                    _nid(eθ,   er,   ez+1),    # 4  ξ=-1 η=-1 ζ=+1  inner θ-low  z-high
                    _nid(eθ,   er+1, ez+1),    # 5  ξ=+1 η=-1 ζ=+1  outer θ-low  z-high
                    _nid(eθ+1, er+1, ez+1),    # 6  ξ=+1 η=+1 ζ=+1  outer θ-high z-high
                    _nid(eθ+1, er,   ez+1),    # 7  ξ=-1 η=+1 ζ=+1  inner θ-high z-high
                ]
                e += 1

    return nodes, elements
