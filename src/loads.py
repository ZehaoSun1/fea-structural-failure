"""
Phase 4 load case builder.

Physical context
----------------
Vehicle parameters from rocket-sim (rocket-sim/src/rocket_params.py):
  mass_wet = 0.500 kg  (0.4 kg dry + 0.1 kg propellant in simulation model)
  mass_dry = 0.400 kg
  body OD  = 54 mm (ref_diameter = 0.054 m confirmed body tube outer diameter)
  Cd       = 0.4
  A_ref    = π × (0.027 m)²

Motor from Estes F50 / AeroTech F50T NAR-certified thrust curve
(rocket-sim/data/motor_estes_f50_certified.csv):
  Peak thrust   : 79.6 N  (at t ≈ 0.025 s)
  Average thrust: 53.7 N
  Burn time     : 1.40 s
  Total impulse : 76.8 N·s

A self-contained 1-D numerical integration using the embedded F50 thrust curve
extracts:
  T_peak   = 79.6 N  (certified peak, used for LC1 and LC3 design loads)
  q_peak   = peak dynamic pressure (Pa, from the full flight integration)
  F_lat    = T_peak × sin(gimbal_max) — worst-case lateral gimbal force

Three static load cases (LC) are built:

  LC1 — Pure axial thrust (compression)
         Uniform downward force at the top ring of nodes.
         BCs: all DOFs fixed at the base ring (z ≈ 0).
         Analytical check: σ_z = T_axial / A_cs  (uniform through the wall).

  LC2 — Peak dynamic pressure (external hoop loading)
         Inward normal distributed pressure on the outer cylindrical surface.
         Computed via 2×2 Gauss integration over each outer element face (ξ=+1).
         Analytical check: σ_θθ ≈ −q · R / t  (thin-wall hoop stress).

  LC3 — Combined axial + bending (governing)
         Same axial load as LC1 PLUS a lateral shear force at the top ring.
         The lateral force T_peak · sin(gimbal_max) is the gimbal's sideways
         thrust component.  Applied at z=L on a tube fixed at z=0, it acts
         as a cantilever: M(z) = F_lat · (L − z),  peak M at z=0.
         This creates the largest bending stress at the base (motor mount),
         which is the expected critical location.

Material — 6061-T6 Aluminium  (MIL-HDBK-5J / Matweb)
  E        = 69.0 GPa
  ν        = 0.33
  σ_yield  = 276 MPa
  ρ_mat    = 2700 kg/m³
"""

import numpy as np

# ---------------------------------------------------------------------------
# Material constants (6061-T6 Aluminium)
# ---------------------------------------------------------------------------
AL_E       = 69.0e9    # Young's modulus (Pa)
AL_NU      = 0.33      # Poisson's ratio
AL_SY      = 276.0e6   # Yield strength (Pa)  — used in Phase 5
AL_RHO     = 2700.0    # Density (kg/m³)


# ---------------------------------------------------------------------------
# Rocket parameters — rocket-sim validated vehicle (Estes F50, 54mm body tube)
# Source: rocket-sim/src/rocket_params.py and motor_estes_f50_certified.csv
# ---------------------------------------------------------------------------
_G        = 9.81
_RHO0     = 1.225                             # sea-level air density (kg/m³)
_H_SCALE  = 8500.0                            # atmospheric scale height (m)
_MASS_WET = 0.500                             # kg  (at launch)
_MASS_DRY = 0.400                             # kg  (at burnout)
_CD       = 0.4                               # drag coefficient (rocket-sim value)
_A_REF    = np.pi * 0.027**2                  # m²  reference area from 54mm OD
_GIMBAL   = np.radians(15.0)                  # max gimbal deflection

# Estes F50 certified thrust curve (embedded; source: motor_estes_f50_certified.csv)
# Peak 79.6 N at t=0.025 s; avg 53.7 N; burn time 1.40 s; total impulse 76.8 N·s
_F50_TIME   = np.array([0.000, 0.010, 0.025, 0.050, 0.100, 0.200, 0.350, 0.550,
                         0.750, 0.950, 1.100, 1.200, 1.280, 1.310, 1.340, 1.370, 1.400])
_F50_THRUST = np.array([0.0,  50.0,  79.6,  73.0,  65.0,  58.0,  56.0,  56.0,
                         56.0,  58.0,  58.0,  57.0,  55.0,  42.0,  22.0,   8.0,   0.0])
_BURN_TIME  = 1.40    # s
_T_MAX      = float(_F50_THRUST.max())        # 79.6 N — peak thrust for LC1/LC3
_MDOT       = (_MASS_WET - _MASS_DRY) / _BURN_TIME   # constant mass-flow (kg/s)


def _air_density(z):
    return _RHO0 * np.exp(-max(z, 0.0) / _H_SCALE)


def _thrust_f50(t):
    """F50 thrust (N) at time t; 0 outside [0, burn_time]."""
    if t < 0.0 or t > _BURN_TIME:
        return 0.0
    return float(np.interp(t, _F50_TIME, _F50_THRUST))


def rocket_sim_peak_loads(dt=0.02):
    """
    Integrate the 1-D vertical EOM using the certified F50 thrust curve and
    the rocket-sim vehicle (0.5 kg wet, 54mm OD, Cd=0.4) to extract peak loads.

    Returns
    -------
    T_peak  : float  peak axial thrust (N) = 79.6 N (F50 certified peak)
    q_peak  : float  peak dynamic pressure (Pa)
    F_lat   : float  peak lateral gimbal force (N) = T_peak * sin(gimbal_max)
    v_peak  : float  peak speed (m/s)  — for reporting only
    t_peak_q: float  time at peak q (s) — for reporting only
    """
    z, v, m = 0.0, 0.0, _MASS_WET
    t = 0.0

    q_peak   = 0.0
    v_peak   = 0.0
    t_peak_q = 0.0

    while True:
        thrust = _thrust_f50(t)
        dm     = -_MDOT * dt if t < _BURN_TIME else 0.0

        rho  = _air_density(z)
        drag = 0.5 * rho * _CD * _A_REF * v * abs(v)

        a  = (thrust - drag) / max(m, _MASS_DRY) - _G
        z += v  * dt
        v += a  * dt
        m  = max(m + dm, _MASS_DRY)
        t += dt

        q = 0.5 * rho * v**2
        if q > q_peak:
            q_peak   = q
            t_peak_q = t
        if v > v_peak:
            v_peak = v

        if z < 0.0 and t > 5.0:
            break
        if t > 300.0:
            break

    T_peak = _T_MAX                      # 79.6 N (certified F50 peak)
    F_lat  = T_peak * np.sin(_GIMBAL)

    return T_peak, q_peak, F_lat, v_peak, t_peak_q


# ---------------------------------------------------------------------------
# Boundary conditions: base ring (z ≈ 0)
# ---------------------------------------------------------------------------

def base_constrained_dofs(nodes, z_tol=1e-9):
    """
    Return all DOF indices for nodes whose z-coordinate is ≤ z_tol.

    These represent the motor-mount ring at z=0 — the structural attachment
    point where the body tube is constrained in all directions.
    """
    mask = nodes[:, 2] <= z_tol
    base_nodes = np.where(mask)[0]
    dofs = np.concatenate([3*n + np.array([0, 1, 2]) for n in base_nodes])
    return dofs.astype(np.int32)


def top_node_indices(nodes, L, z_tol=1e-9):
    """Return global node indices for all nodes at z ≈ L (top ring)."""
    mask = nodes[:, 2] >= L - z_tol
    return np.where(mask)[0]


# ---------------------------------------------------------------------------
# LC1: Uniform axial compression
# ---------------------------------------------------------------------------

def build_load_axial(nodes, L, T_axial):
    """
    Load vector for pure axial thrust compression.

    The motor exerts T_axial upward at z=0; the body tube carries this force
    to the nose cone / payload at z=L.  In the fixed-base FEA formulation,
    this is equivalently an equal downward (−z) force at the top ring; the
    fixed base reacts upward, creating uniform axial compression.

    Each top-ring node receives an equal share: F_z = −T_axial / n_top.
    """
    n_dof = 3 * nodes.shape[0]
    f = np.zeros(n_dof)

    top_idx = top_node_indices(nodes, L)
    n_top   = len(top_idx)

    fz_per_node = -T_axial / n_top
    for n in top_idx:
        f[3*n + 2] += fz_per_node    # z-DOF, negative = downward = compressive

    return f


# ---------------------------------------------------------------------------
# LC2: External dynamic pressure (outer surface)
# ---------------------------------------------------------------------------

def build_load_pressure(nodes, elements, q_ext):
    """
    Consistent nodal load vector for uniform external pressure q_ext (Pa)
    on the outer cylindrical surface.

    The outer face of each element is the ξ=+1 face in the mesh.py ordering:
      local nodes [1, 2, 6, 5]  ↔  face (η, ζ) = [(-1,-1),(+1,-1),(+1,+1),(-1,+1)]

    2×2 Gauss integration over each face:
      f_k += w_i · w_j · N_fk(η_i, ζ_j) · (−q_ext) · (a × b)
    where  a = dX/dη,  b = dX/dζ  (tangent vectors at the Gauss point),
    (a × b) = outward area-weighted normal,  and −q_ext converts outward-normal
    convention to inward compressive traction.
    """
    n_dof = 3 * nodes.shape[0]
    f     = np.zeros(n_dof)

    # 2-point Gauss on [-1, 1]
    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    gw = np.array([1.0, 1.0])

    # Outer face = local nodes [1, 2, 6, 5] in mesh.py's ξ↔r, η↔θ, ζ↔z ordering.
    # Face-natural-coord ordering (η, ζ):
    #   face node 0 → global local 1: η=-1, ζ=-1
    #   face node 1 → global local 2: η=+1, ζ=-1
    #   face node 2 → global local 6: η=+1, ζ=+1
    #   face node 3 → global local 5: η=-1, ζ=+1
    face_local_idx = np.array([1, 2, 6, 5])

    def _face_N_dN(eta, zeta):
        """Bilinear quad shape functions and derivatives at (η, ζ)."""
        N = 0.25 * np.array([(1-eta)*(1-zeta),
                              (1+eta)*(1-zeta),
                              (1+eta)*(1+zeta),
                              (1-eta)*(1+zeta)])
        dN_deta  = 0.25 * np.array([-(1-zeta),  (1-zeta),  (1+zeta), -(1+zeta)])
        dN_dzeta = 0.25 * np.array([-(1-eta),  -(1+eta),   (1+eta),   (1-eta) ])
        return N, dN_deta, dN_dzeta

    for conn in elements:
        face_gn = conn[face_local_idx]    # (4,) global node indices of the outer face
        fc      = nodes[face_gn]           # (4, 3) physical coordinates

        for wi, eta in zip(gw, gp):
            for wj, zeta in zip(gw, gp):
                N, dN_de, dN_dz = _face_N_dN(eta, zeta)

                # Tangent vectors: a = dX/dη,  b = dX/dζ
                a = dN_de  @ fc    # (3,)
                b = dN_dz  @ fc    # (3,)

                # Outward area-weighted normal  n = a × b
                n_out = np.cross(a, b)

                # Inward traction = −q_ext · n_out
                traction = -q_ext * n_out

                for k in range(4):
                    gn = face_gn[k]
                    f[3*gn : 3*gn+3] += wi * wj * N[k] * traction

    return f


# ---------------------------------------------------------------------------
# LC3: Combined axial + lateral bending (governing load case)
# ---------------------------------------------------------------------------

def build_load_combined(nodes, L, T_axial, F_lat, lat_dir=None):
    """
    Load vector for combined axial compression + lateral (bending) force.

    Lateral force F_lat = T_max · sin(gimbal_max) applied at z=L (top ring).
    With the base fixed at z=0, this creates cantilever bending:
      M(z) = F_lat · (L − z),  maximum at z=0.

    Parameters
    ----------
    lat_dir : (3,) direction of lateral force, default +x = [1, 0, 0]
    """
    if lat_dir is None:
        lat_dir = np.array([1.0, 0.0, 0.0])

    n_dof = 3 * nodes.shape[0]
    f     = np.zeros(n_dof)

    top_idx = top_node_indices(nodes, L)
    n_top   = len(top_idx)

    fz_per_node   = -T_axial / n_top
    flat_per_node =  F_lat   / n_top

    for n in top_idx:
        f[3*n + 2] += fz_per_node                # axial: −z (compressive)
        f[3*n    ] += flat_per_node * lat_dir[0]  # lateral x
        f[3*n + 1] += flat_per_node * lat_dir[1]  # lateral y

    return f


# ---------------------------------------------------------------------------
# Analytical cross-checks (for tests and reporting)
# ---------------------------------------------------------------------------

def analytical_axial_stress(T_axial, R_o, t):
    """
    Uniform axial stress under pure compression: σ_z = −T / A_cs.
    A_cs = π (R_o² − R_i²).  Returns σ_z (Pa, negative = compressive).
    """
    R_i  = R_o - t
    A_cs = np.pi * (R_o**2 - R_i**2)
    return -T_axial / A_cs


def analytical_bending_stress(F_lat, L, R_o, t):
    """
    Peak bending stress amplitude at z=0 from a lateral tip load at z=L.

    M_max = F_lat · L  (cantilever bending moment at fixed base)
    σ_bending = M_max · R_o / I,  where I = π(R_o⁴ − R_i⁴) / 4.

    Returns the amplitude (Pa, positive); actual stress is ±σ_bending
    depending on which side of the neutral axis.
    """
    R_i = R_o - t
    I   = np.pi / 4.0 * (R_o**4 - R_i**4)
    M   = F_lat * L
    return M * R_o / I


def analytical_hoop_stress(q_ext, R_o, t):
    """
    Thin-wall hoop stress under external pressure: σ_θθ = −q · R_avg / t.
    Returns σ_θθ (Pa, negative = compressive).
    """
    R_avg = R_o - 0.5 * t
    return -q_ext * R_avg / t


def classical_buckling_stress(E, nu, R_o, t):
    """
    Classical thin-shell axial buckling stress (Timoshenko & Gere, 1961;
    NASA SP-8007):

      σ_cr_theory = E · t / (R_avg · √(3 · (1 − ν²)))

    Real cylinders buckle at ~20–60% of this theoretical value due to
    imperfection sensitivity (Koiter 1945).  A 60% knockdown is used here
    as a commonly cited aerospace lower bound.

    Returns (σ_cr_theory, σ_cr_practical) both in Pa.
    """
    R_avg = R_o - 0.5 * t
    factor = np.sqrt(3.0 * (1.0 - nu**2))
    sigma_cr_theory    = E * t / (R_avg * factor)
    sigma_cr_practical = 0.6 * sigma_cr_theory
    return sigma_cr_theory, sigma_cr_practical
