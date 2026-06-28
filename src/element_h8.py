"""
8-node isoparametric hexahedral (H8 / brick) element.

Natural coordinate system: (xi, eta, zeta) in [-1, 1]^3.
Physical coordinate system: (x, y, z).

Node ordering (standard isoparametric hex, Zienkiewicz & Taylor Vol.1 Fig 8.3):

  Bottom face (zeta = -1), counter-clockwise from (-1,-1,-1):
    node 0: (xi=-1, eta=-1, zeta=-1)
    node 1: (xi=+1, eta=-1, zeta=-1)
    node 2: (xi=+1, eta=+1, zeta=-1)
    node 3: (xi=-1, eta=+1, zeta=-1)

  Top face (zeta = +1), same pattern:
    node 4: (xi=-1, eta=-1, zeta=+1)
    node 5: (xi=+1, eta=-1, zeta=+1)
    node 6: (xi=+1, eta=+1, zeta=+1)
    node 7: (xi=-1, eta=+1, zeta=+1)

For a unit cube [0,1]^3 this maps as: x=(1+xi)/2, y=(1+eta)/2, z=(1+zeta)/2.

DOF ordering: node i occupies DOFs [3i, 3i+1, 3i+2] = [ux_i, uy_i, uz_i].
Total DOFs per element: 8 nodes x 3 DOFs = 24.
"""

import numpy as np

# Natural coordinates of each node: shape (8,) each
_XI  = np.array([-1, +1, +1, -1, -1, +1, +1, -1], dtype=float)
_ETA = np.array([-1, -1, +1, +1, -1, -1, +1, +1], dtype=float)
_ZET = np.array([-1, -1, -1, -1, +1, +1, +1, +1], dtype=float)

# 2-point Gauss-Legendre quadrature on [-1, 1].
# Points: +/- 1/sqrt(3).  Weights: 1.0 each.
# Exactly integrates polynomials of degree <= 2n-1 = 3.
# For H8, the integrand in K_e is degree <= 2 in each variable for regular
# (parallelepiped) elements, so 2x2x2 = 8 points is sufficient.
# Reference: Abramowitz & Stegun Table 25.4, n=2.
_GP = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
_GW = np.array([1.0, 1.0])

# Pairs of node indices forming the 12 edges of the hex (for visualisation).
ELEMENT_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),   # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),   # top face
    (0, 4), (1, 5), (2, 6), (3, 7),   # vertical edges
]


def shape_functions(xi, eta, zeta):
    """
    Trilinear H8 shape functions and their natural-coordinate derivatives.

    N_i(xi, eta, zeta) = (1/8)(1 + xi_i * xi)(1 + eta_i * eta)(1 + zeta_i * zeta)

    Physical interpretation: N_i weights node i's contribution when
    interpolating any field inside the element.  N_i = 1 at node i,
    N_i = 0 at all other nodes (Kronecker-delta property).
    Together they satisfy SUM(N_i) = 1 (partition of unity), which
    guarantees rigid-body completeness.

    Returns
    -------
    N       : (8,)  shape function values at (xi, eta, zeta)
    dN_dnat : (3,8) derivatives [dN/dxi ; dN/deta ; dN/dzeta], one column per node
    """
    N        = 0.125 * (1 + _XI*xi)  * (1 + _ETA*eta)  * (1 + _ZET*zeta)
    dN_dxi   = 0.125 *  _XI          * (1 + _ETA*eta)  * (1 + _ZET*zeta)
    dN_deta  = 0.125 * (1 + _XI*xi)  *  _ETA           * (1 + _ZET*zeta)
    dN_dzeta = 0.125 * (1 + _XI*xi)  * (1 + _ETA*eta)  *  _ZET
    return N, np.vstack([dN_dxi, dN_deta, dN_dzeta])   # (3,8)


def jacobian(dN_dnat, coords):
    """
    Isoparametric Jacobian J (3x3) and its inverse.

    The isoparametric mapping interpolates physical coordinates from the
    same shape functions used for displacements:
      x(xi,eta,zeta) = SUM_i N_i(xi,eta,zeta) * x_i

    The Jacobian is the derivative of this mapping:
      J[i,j] = d(x_j)/d(xi_i) = SUM_k dN_k/d(xi_i) * x_j^(k)
    written as  J = dN_dnat @ coords.

    det(J) is the volume scaling factor: dV_physical = det(J) * dV_natural.
    A positive det(J) at every Gauss point confirms the element is not
    inverted and the mapping is one-to-one.

    Parameters
    ----------
    dN_dnat : (3,8) shape function natural-coord derivatives
    coords  : (8,3) physical node coordinates [x, y, z]

    Returns
    -------
    J, detJ, Jinv
    """
    J    = dN_dnat @ coords        # (3,8).(8,3) -> (3,3)
    detJ = np.linalg.det(J)
    Jinv = np.linalg.inv(J)
    return J, detJ, Jinv


def b_matrix(dN_dnat, Jinv):
    """
    Strain-displacement matrix B (6x24).

    Relates nodal displacements u (24,) to engineering strains e (6,):
      e = B u
      e = [exx, eyy, ezz, gxy, gyz, gxz]^T   (Voigt notation,
                                                engineering shear g = 2*e_tensor)

    Physical shape function derivatives via the chain rule:
      [dN_i/dx, dN_i/dy, dN_i/dz]^T = J^{-1} [dN_i/dxi, dN_i/deta, dN_i/dzeta]^T

    For each node i, the 6x3 sub-block B_i occupies columns [3i, 3i+1, 3i+2]:

      row 0 (exx = du/dx):           [dN/dx,     0,       0    ]
      row 1 (eyy = dv/dy):           [0,      dN/dy,      0    ]
      row 2 (ezz = dw/dz):           [0,         0,   dN/dz    ]
      row 3 (gxy = du/dy + dv/dx):   [dN/dy,  dN/dx,     0    ]
      row 4 (gyz = dv/dz + dw/dy):   [0,      dN/dz,  dN/dy   ]
      row 5 (gxz = du/dz + dw/dx):   [dN/dz,     0,   dN/dx   ]

    This is the standard Voigt-notation B matrix (Cook et al. eq. 3.1-8).
    """
    # Physical derivatives: (3,8) where row 0=d/dx, row 1=d/dy, row 2=d/dz
    dN_dx = Jinv @ dN_dnat    # (3,3).(3,8) -> (3,8)

    B = np.zeros((6, 24))
    for i in range(8):
        nx, ny, nz = dN_dx[0, i], dN_dx[1, i], dN_dx[2, i]
        c = 3 * i              # first DOF column for node i
        B[0, c  ] = nx                       # exx = du/dx
        B[1, c+1] = ny                       # eyy = dv/dy
        B[2, c+2] = nz                       # ezz = dw/dz
        B[3, c  ] = ny;  B[3, c+1] = nx     # gxy = du/dy + dv/dx
        B[4, c+1] = nz;  B[4, c+2] = ny     # gyz = dv/dz + dw/dy
        B[5, c  ] = nz;  B[5, c+2] = nx     # gxz = du/dz + dw/dx
    return B


def stiffness_matrix(coords, D):
    """
    Element stiffness matrix K_e (24x24) by 2x2x2 Gauss quadrature.

    K_e = integral_V  B^T D B dV
        ~ SUM_{i,j,k} w_i * w_j * w_k * B(xi_i, eta_j, zeta_k)^T
                                        * D
                                        * B(xi_i, eta_j, zeta_k)
                                        * det(J(xi_i, eta_j, zeta_k))

    Why Gauss quadrature? B and det(J) are polynomial functions of the
    natural coordinates; Gauss quadrature evaluates the integral exactly
    (for regular elements) by sampling at carefully chosen points rather
    than over the full volume.  The 2-point rule in each direction
    (2x2x2 = 8 total evaluation points) is the standard choice for H8.

    The result is symmetric (K_e = K_e^T) and positive semi-definite with
    exactly 6 zero eigenvalues (the 6 rigid-body modes of a free 3D solid).

    Parameters
    ----------
    coords : (8,3) physical node coordinates
    D      : (6,6) constitutive matrix (from isotropic_D or equivalent)

    Returns
    -------
    K_e : (24,24) element stiffness matrix
    """
    K_e = np.zeros((24, 24))
    for wi, xi in zip(_GW, _GP):
        for wj, eta in zip(_GW, _GP):
            for wk, zeta in zip(_GW, _GP):
                _, dN_dnat    = shape_functions(xi, eta, zeta)
                _, detJ, Jinv = jacobian(dN_dnat, coords)
                B             = b_matrix(dN_dnat, Jinv)
                K_e += wi * wj * wk * detJ * (B.T @ D @ B)
    return K_e


def stress_at_point(xi, eta, zeta, coords, D, u_elem):
    """
    Stress vector at a given natural-coordinate point via  s = D B u.

    s = [sxx, syy, szz, txy, tyz, txz]  (Pa)

    For a regular cube under uniform loading, stress is constant throughout
    the element; evaluating at the centroid (xi=eta=zeta=0) is sufficient.
    """
    _, dN_dnat    = shape_functions(xi, eta, zeta)
    _, _, Jinv    = jacobian(dN_dnat, coords)
    B             = b_matrix(dN_dnat, Jinv)
    return D @ (B @ u_elem)
