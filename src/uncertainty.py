"""
Phase 6 load uncertainty model.

Sources
-------
Thrust scale:
  rocket-sim src/monte_carlo.py MonteCarloConfig:
    thrust_scale_std = 0.05  (±5% 1σ, NFPA 1125 certified-motor tolerance)
    clipped to ±30% to remove unphysical tails.

Launch cant angle (dominant gimbal source during powered flight):
  rocket-sim src/monte_carlo.py MonteCarloConfig:
    cant_angle_mean_deg = 2.0, cant_angle_std_deg = 0.5
  The GNC corrects cant throughout the burn; the effective structural gimbal
  is approximately the cant angle.

Wind speed:
  rocket-sim src/monte_carlo.py MonteCarloConfig:
    wind_speed_mean_ms = 5.0, wind_speed_std_ms = 2.0
  Wind drives dynamic pressure (LC2) and a tiny wind-correction gimbal term.
  From gnc-closed-loop Phase 6 (0–20 m/s sweep), the LQR controller saturates
  near the crossover wind — but for the fea rocket (T_peak=79.6 N, A_ref small),
  even at 20 m/s wind the required wind-correction gimbal is only ~0.16°,
  far below the cant angle uncertainty.  Wind is therefore NOT the structural
  load driver; it drives landing dispersion (rocket-sim), not body-tube stress.

The LC3 stress formula is calibrated to reproduce the Phase 4/5 FEA result:
    T = 79.6 N, θ_g = 15°  →  σ_VM = 2622.14 kPa  →  SF = 105.3×
"""

import numpy as np
from dataclasses import dataclass

from .loads import _T_MAX, _CD, _A_REF, AL_SY, _GIMBAL

# ── Tube geometry (matches validate_phase4.py / validate_phase5.py) ───────────
_R_O    = 0.027   # outer radius (m) — 54 mm OD, rocket-sim confirmed
_T_WALL = 0.002   # wall thickness (m) — standard 2 mm Al
_L      = 0.500   # tube length (m)

# Cross-section properties (hollow cylinder)
_R_I  = _R_O - _T_WALL
_A_CS = np.pi * (_R_O**2 - _R_I**2)           # m²
_I    = np.pi / 4.0 * (_R_O**4 - _R_I**4)     # m⁴, bending second moment

# Governing element centroid (2nd ring from base, z = 37.5 mm).
# The 1st ring (z=12.5 mm) shows lower FEA stress due to the fixed-base
# constraint relief (Saint-Venant end effect): full fixity partially cancels
# the applied moment right at z=0.  Phase 4/5 FEA peak is at z=37.5 mm.
_N_AXIAL = 20
_Z_C = _L / _N_AXIAL * 1.5    # = 37.5 mm

# Bending stress coefficient: σ_bend = T · sin(θ) · K_bend
_K_BEND = (_L - _Z_C) * _R_O / _I    # (L-z_c)·R_o/I  [m⁻¹]

# FEA calibration factor.
# At the Phase 4 reference condition (T=79.6 N, θ=15°):
#   Analytical (beam theory at z_c=37.5mm): σ_VM = 2570.8 kPa
#   FEA result:                             σ_VM = 2622.14 kPa
# Calibration absorbs Q6 element shear coupling and fixed-base 3D effects.
_sigma_beam_ref = _T_MAX / _A_CS + _T_MAX * np.sin(_GIMBAL) * _K_BEND
_CAL = 2622.14e3 / _sigma_beam_ref   # ≈ 1.0204


# ── Uncertainty configuration ─────────────────────────────────────────────────

@dataclass
class FlightUncertaintyConfig:
    """
    Probability distributions for all uncertain load inputs.

    All distributions sourced directly from rocket-sim and gnc-closed-loop
    validated characterizations (see module docstring for citations).
    """
    # Thrust scale factor: N(1, 0.05) clipped ±30%
    # Source: rocket-sim MonteCarloConfig.thrust_scale_std
    thrust_scale_std:  float = 0.05
    thrust_scale_clip: float = 0.30

    # Launch cant angle (degrees): N(2, 0.5) truncated at 0
    # Source: rocket-sim MonteCarloConfig: cant_angle_mean/std
    cant_angle_mean_deg: float = 2.0
    cant_angle_std_deg:  float = 0.5

    # Wind speed (m/s): N(5, 2) truncated at 0
    # Source: rocket-sim MonteCarloConfig: wind_speed_mean/std
    wind_speed_mean_ms: float = 5.0
    wind_speed_std_ms:  float = 2.0

    # GNC gimbal hard cap (from gnc-closed-loop dynamics.py: gimbal_max=15°)
    gimbal_max_deg: float = 15.0

    n_sims: int = 2000
    seed:   int = 42


# ── Sampling ──────────────────────────────────────────────────────────────────

def sample_flight_loads(config: FlightUncertaintyConfig) -> dict:
    """
    Sample n_sims independent flights from the characterised distributions.

    Returns
    -------
    dict with (n_sims,) float arrays:
        thrust_peak_N   peak thrust during flight (N)
        theta_g_deg     effective max structural gimbal angle during burn (deg)
        v_wind_ms       sampled wind speed (m/s)
        k_thrust        thrust scale factor (dimensionless)
        theta_cant_deg  launch cant correction gimbal (deg) — dominant term
        theta_wind_deg  wind-correction gimbal increment (deg) — minor term
    """
    rng = np.random.default_rng(config.seed)
    n   = config.n_sims

    # Thrust scale: N(1, σ_T), clipped to ±30%
    k_thrust    = np.clip(rng.normal(1.0, config.thrust_scale_std, n),
                          1.0 - config.thrust_scale_clip,
                          1.0 + config.thrust_scale_clip)
    thrust_peak = k_thrust * _T_MAX

    # Wind speed: N(μ, σ), truncated at 0
    v_wind = np.maximum(0.0, rng.normal(config.wind_speed_mean_ms,
                                         config.wind_speed_std_ms, n))

    # Launch cant angle: N(2, 0.5), truncated at 0 — dominant gimbal source
    theta_cant = np.maximum(0.0, rng.normal(config.cant_angle_mean_deg,
                                              config.cant_angle_std_deg, n))

    # Wind-correction gimbal: aerodynamic equilibrium at peak thrust moment.
    # At t=0.025s (F50 peak), the rocket has barely moved so the wind creates
    # a lateral drag: F_wind = 0.5·ρ·v_w²·Cd·A_ref (axial aero model).
    # The GNC counteracts with thrust vector tilt: T·sin(θ_wind) = F_wind.
    # For v_w = 20 m/s (gnc Phase 6 maximum): θ_wind ≈ 0.16° (negligible).
    rho_air    = 1.225                                  # kg/m³ sea-level
    F_wind_lat = 0.5 * rho_air * v_wind**2 * _CD * _A_REF
    theta_wind = np.degrees(np.arcsin(
        np.clip(F_wind_lat / thrust_peak, 0.0, 1.0)
    ))

    # Effective gimbal: cant + wind correction, hard-capped at 15°
    theta_g = np.minimum(config.gimbal_max_deg, theta_cant + theta_wind)

    return {
        "thrust_peak_N":   thrust_peak,
        "theta_g_deg":     theta_g,
        "v_wind_ms":       v_wind,
        "k_thrust":        k_thrust,
        "theta_cant_deg":  theta_cant,
        "theta_wind_deg":  theta_wind,
    }


# ── SF formula ────────────────────────────────────────────────────────────────

def analytical_sf_lc3(thrust_N: np.ndarray,
                       theta_g_deg: np.ndarray) -> np.ndarray:
    """
    LC3 safety factor from the FEA-calibrated analytical beam formula.

    Combined axial + bending stress at the governing element centroid z_c:

        σ_axial = T / A_cs
        σ_bend  = T · sin(θ_g) · (L - z_c) · R_o / I
        σ_VM    = CAL · (σ_axial + σ_bend)    [uniaxial Von Mises]
        SF      = σ_yield / σ_VM

    Bending dominates: σ_bend / σ_axial ≈ 9.6 at θ_g = 15°.
    Calibration factor CAL ≈ 1.0204 (see module docstring).

    Validated reference point: T=79.6 N, θ=15° → SF = 105.3× (Phase 4/5 FEA).
    """
    theta_rad  = np.radians(theta_g_deg)
    sigma_VM   = _CAL * (thrust_N / _A_CS
                         + thrust_N * np.sin(theta_rad) * _K_BEND)
    return AL_SY / sigma_VM


# ── Wind-correction sensitivity (for reporting gnc Phase 6 connection) ────────

def wind_correction_gimbal_deg(v_wind_ms: np.ndarray,
                                thrust_N:  float = _T_MAX) -> np.ndarray:
    """
    Compute the wind-correction gimbal angle (degrees) vs wind speed.

    Used to show the gnc Phase 6 crossover wind maps to a structurally
    negligible gimbal increment for the fea rocket.
    """
    rho_air    = 1.225
    F_wind_lat = 0.5 * rho_air * v_wind_ms**2 * _CD * _A_REF
    return np.degrees(np.arcsin(np.clip(F_wind_lat / thrust_N, 0.0, 1.0)))
