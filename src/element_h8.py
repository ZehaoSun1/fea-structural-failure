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


def mass_matrix(coords, rho):
    """
    Element consistent mass matrix M_e (24x24) by 2x2x2 Gauss quadrature.

    From d'Alembert's principle / the virtual work of inertial forces, the
    consistent mass matrix is:
      M_e = integral_V  rho * N^T N  dV
    where N (3x24) is the displacement INTERPOLATION matrix (not its
    gradient, unlike B in K_e):
      {u, v, w}^T = N @ u_e,   N[0,3i]=N[1,3i+1]=N[2,3i+2] = N_i(xi,eta,zeta)

    M_e[p,q] couples the inertial force on DOF p to an acceleration on DOF q
    through their shared shape-function overlap -- nodes whose shape
    functions overlap more (e.g. adjacent corners of the same element) are
    more strongly inertially coupled than this simple physical picture of
    "each node carries its own lump of mass" would suggest. This is the
    standard Galerkin / CONSISTENT mass matrix (as opposed to a diagonal
    LUMPED mass matrix obtained by row-summing M_e); consistent mass gives
    more accurate natural frequencies on coarse meshes (Cook et al., Ch. 11).

    The integrand N_i*N_j is degree <= 2 in each natural coordinate (same
    polynomial order as the K_e integrand for a regular parallelepiped), so
    the same 2x2x2 Gauss rule used for stiffness is also exact here.

    Note: this uses the STANDARD (compatible) H8 shape functions, even when
    the companion stiffness matrix uses the Q6 incompatible-mode enhancement
    (stiffness_matrix_q6). The Q6 bubble DOFs are internal and statically
    condensed out of K; giving them independent inertia would require a
    separate dynamic condensation that is unnecessary at this project's
    level of fidelity. This is the standard engineering simplification:
    consistent mass from compatible nodal shape functions only.

    Parameters
    ----------
    coords : (8,3) physical node coordinates
    rho    : float  material density (kg/m^3)

    Returns
    -------
    M_e : (24,24) element consistent mass matrix
    """
    M_e = np.zeros((24, 24))
    for wi, xi in zip(_GW, _GP):
        for wj, eta in zip(_GW, _GP):
            for wk, zeta in zip(_GW, _GP):
                N, dN_dnat = shape_functions(xi, eta, zeta)
                _, detJ, _ = jacobian(dN_dnat, coords)

                Nmat = np.zeros((3, 24))
                for i in range(8):
                    Nmat[0, 3*i]   = N[i]
                    Nmat[1, 3*i+1] = N[i]
                    Nmat[2, 3*i+2] = N[i]

                M_e += wi * wj * wk * detJ * rho * (Nmat.T @ Nmat)
    return M_e


def _incompatible_b_matrix(xi, eta, zeta, Jinv_c):
    """
    Strain-displacement matrix for the 9 incompatible (internal) modes (6x9).

    Wilson (1973) / Taylor et al. (1976) incompatible shape functions:
      G_0(xi,eta,zeta)  = 1 - xi^2
      G_1(xi,eta,zeta)  = 1 - eta^2
      G_2(xi,eta,zeta)  = 1 - zeta^2

    Each G_k is paired with all three displacement components, giving 9 DOFs:
      lambda = [lam_{G0,x}, lam_{G0,y}, lam_{G0,z},
                lam_{G1,x}, lam_{G1,y}, lam_{G1,z},
                lam_{G2,x}, lam_{G2,y}, lam_{G2,z}]

    The CENTROID Jacobian inverse Jinv_c (at xi=eta=zeta=0) is used instead
    of the Gauss-point Jinv.  This is the Taylor (1976) patch-test correction:
    for distorted (non-parallelepiped) elements the centroid Jacobian makes
    the incompatible strains orthogonal to constant-strain states, ensuring
    the element passes the patch test.  For regular brick elements Jinv is
    constant so Jinv_c = Jinv everywhere and the correction has no effect.

    Physical gradients:  dG_phys[:, k] = Jinv_c @ dG_dnat[k]
    where dG_dnat[k] = natural-coord gradient of G_k.

    Returns B_inc : (6, 9)
    """
    # Natural-coord gradients of the 3 bubble functions
    dG_dnat = np.array([
        [-2.0*xi,   0.0,       0.0      ],   # dG_0/d(xi,eta,zeta)
        [ 0.0,     -2.0*eta,   0.0      ],   # dG_1/d(xi,eta,zeta)
        [ 0.0,      0.0,      -2.0*zeta ],   # dG_2/d(xi,eta,zeta)
    ])  # (3, 3)

    # Physical gradients: column k = [dGk/dx, dGk/dy, dGk/dz]
    dG_phys = Jinv_c @ dG_dnat.T   # (3, 3)

    B_inc = np.zeros((6, 9))
    for k in range(3):
        nx, ny, nz = dG_phys[0, k], dG_phys[1, k], dG_phys[2, k]
        c = 3 * k
        # lambda_{Gk, ux}: Gk contributes to ux only
        B_inc[0, c  ] = nx          # exx = d(ux)/dx
        B_inc[3, c  ] = ny          # gxy += d(ux)/dy
        B_inc[5, c  ] = nz          # gxz += d(ux)/dz
        # lambda_{Gk, uy}: Gk contributes to uy only
        B_inc[1, c+1] = ny          # eyy = d(uy)/dy
        B_inc[3, c+1] = nx          # gxy += d(uy)/dx
        B_inc[4, c+1] = nz          # gyz += d(uy)/dz
        # lambda_{Gk, uz}: Gk contributes to uz only
        B_inc[2, c+2] = nz          # ezz = d(uz)/dz
        B_inc[4, c+2] = ny          # gyz += d(uz)/dy
        B_inc[5, c+2] = nx          # gxz += d(uz)/dx
    return B_inc


def stiffness_matrix_q6(coords, D):
    """
    Enhanced H8 element stiffness (24x24) with Wilson/Taylor incompatible modes.

    Adds 9 internal incompatible DOFs (3 quadratic bubble functions G_k = 1 - coord_k^2,
    each applied to all three displacement components).  These modes let the element
    represent bending curvature that the trilinear H8 cannot, eliminating shear locking
    in bending-dominated problems.

    Augmented 33x33 system before condensation:
      [K_uu  K_ul] [u]   [f]
      [K_lu  K_ll] [l] = [0]   (no external load on internal DOFs l)

    Static condensation of the 9 internal DOFs:
      l = -K_ll^{-1} K_lu u
      K_condensed = K_uu - K_ul @ inv(K_ll) @ K_lu    (24x24)

    The condensed K_condensed is a drop-in replacement for stiffness_matrix:
    same 24x24 size, same DOF layout, same assembly/BC/solve code unchanged.

    Rigid-body modes: K_condensed still has exactly 6 zero eigenvalues because
    rigid-body motion produces zero strain in both B_reg and B_inc, so both
    K_uu * u_rigid = 0 and K_lu * u_rigid = 0, giving K_condensed * u_rigid = 0.

    Reference: Wilson et al. (1973); Taylor, Beresford & Wilson (1976).

    Parameters
    ----------
    coords : (8, 3) physical node coordinates
    D      : (6, 6) constitutive matrix

    Returns
    -------
    K_condensed : (24, 24)  enhanced element stiffness, ready for assembly
    """
    # Centroid Jacobian inverse for Taylor patch-test correction
    _, dN_c    = shape_functions(0.0, 0.0, 0.0)
    _, _, Jinv_c = jacobian(dN_c, coords)

    K_uu = np.zeros((24, 24))
    K_ul = np.zeros((24, 9))
    K_ll = np.zeros((9, 9))

    for wi, xi in zip(_GW, _GP):
        for wj, eta in zip(_GW, _GP):
            for wk, zeta in zip(_GW, _GP):
                _, dN_dnat    = shape_functions(xi, eta, zeta)
                _, detJ, Jinv = jacobian(dN_dnat, coords)
                B_reg = b_matrix(dN_dnat, Jinv)                       # (6, 24)
                B_inc = _incompatible_b_matrix(xi, eta, zeta, Jinv_c)  # (6, 9)

                w      = wi * wj * wk * detJ
                DB_reg = D @ B_reg    # (6, 24)
                DB_inc = D @ B_inc    # (6, 9)

                K_uu += w * (B_reg.T @ DB_reg)    # (24, 24)
                K_ul += w * (B_reg.T @ DB_inc)    # (24, 9)
                K_ll += w * (B_inc.T @ DB_inc)    # (9, 9)

    # Static condensation: eliminate the 9 internal DOFs analytically
    K_condensed = K_uu - K_ul @ np.linalg.solve(K_ll, K_ul.T)
    return K_condensed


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
