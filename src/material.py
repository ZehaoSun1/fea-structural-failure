import numpy as np


def isotropic_D(E, nu):
    """
    Linear elastic isotropic constitutive matrix D (6x6).

    Maps engineering strain  e = [exx, eyy, ezz, gxy, gyz, gxz]
    to stress                s = [sxx, syy, szz, txy, tyz, txz]  via  s = D e.

    Derived from the generalised Hooke's law using Lame parameters:
      lam = E nu / ((1+nu)(1-2nu))   first Lame constant  (couples volumetric strain to hydrostatic stress)
      mu  = E / (2(1+nu))             shear modulus / second Lame constant

    Normal stress block  D[0:3, 0:3] = lam * ones(3,3) + 2*mu * I_3
    Shear stress block   D[3:6, 3:6] = mu * I_3
    """
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu  = E / (2.0 * (1.0 + nu))

    return np.array([
        [lam + 2*mu, lam,         lam,        0,  0,  0],
        [lam,        lam + 2*mu,  lam,        0,  0,  0],
        [lam,        lam,         lam + 2*mu, 0,  0,  0],
        [0,          0,           0,          mu, 0,  0],
        [0,          0,           0,          0,  mu, 0],
        [0,          0,           0,          0,  0, mu],
    ], dtype=float)
