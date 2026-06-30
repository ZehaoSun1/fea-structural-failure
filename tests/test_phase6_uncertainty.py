"""
Phase 6 tests: load uncertainty model and SF formula.

Tests
-----
1. Thrust scale is within ±30% hard clip for all samples.
2. Cant angle is always non-negative.
3. Wind-correction gimbal is always < 1° at any realistic wind (up to 20 m/s).
4. SF formula matches the Phase 4/5 FEA reference exactly (±0.1%):
       T = 79.6 N, theta_g = 15°  ->  SF = 105.3×
5. Median SF from the MC is >> 4 (structure overwhelmingly safe under
   realistic flight conditions, even at 50th-percentile operating point).
6. 1st-percentile SF is >> the safety threshold (SF=4), confirming that
   even the unlucky tail of the flight distribution is structurally fine.
"""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.loads import _T_MAX, _GIMBAL, AL_SY
from src.uncertainty import (
    FlightUncertaintyConfig,
    sample_flight_loads,
    analytical_sf_lc3,
    wind_correction_gimbal_deg,
)

SAFETY_THRESHOLD = 4.0   # minimum meaningful SF (very conservative engineering floor)
N_SIMS = 2000
SEED   = 123


def _samples():
    cfg = FlightUncertaintyConfig(n_sims=N_SIMS, seed=SEED)
    return sample_flight_loads(cfg)


# ---------------------------------------------------------------------------
# 1. Thrust scale within hard clip bounds
# ---------------------------------------------------------------------------

def test_thrust_scale_clipped():
    """k_thrust must stay within [0.70, 1.30] for all samples."""
    s = _samples()
    k = s["k_thrust"]
    assert k.min() >= 0.70 - 1e-9, f"k_thrust below clip floor: {k.min():.4f}"
    assert k.max() <= 1.30 + 1e-9, f"k_thrust above clip ceiling: {k.max():.4f}"


# ---------------------------------------------------------------------------
# 2. Cant angle is non-negative for all samples
# ---------------------------------------------------------------------------

def test_cant_angle_nonnegative():
    """Cant angle samples are always >= 0 (truncated at zero)."""
    s = _samples()
    assert np.all(s["theta_cant_deg"] >= 0.0), \
        f"Negative cant found: min = {s['theta_cant_deg'].min():.4f} deg"


# ---------------------------------------------------------------------------
# 3. Wind-correction gimbal is structurally negligible at any realistic wind
# ---------------------------------------------------------------------------

def test_wind_correction_gimbal_small():
    """
    At the gnc Phase 6 maximum tested wind (20 m/s), wind-correction gimbal
    < 1° for the fea rocket (T_peak=79.6 N, Cd=0.4, A_ref=pi*0.027^2).

    This confirms wind drives landing dispersion (rocket-sim result), NOT
    body-tube structural loads.
    """
    theta_wind_20 = wind_correction_gimbal_deg(np.array([20.0]))
    assert theta_wind_20[0] < 1.0, (
        f"Wind-correction gimbal at 20 m/s = {theta_wind_20[0]:.3f} deg, "
        f"expected < 1 deg (high T/W ratio makes wind effect negligible)"
    )


# ---------------------------------------------------------------------------
# 4. SF formula matches Phase 4/5 FEA reference within 0.1%
# ---------------------------------------------------------------------------

def test_sf_formula_matches_phase4_fea():
    """
    At the Phase 4 reference condition (T=79.6 N, theta_g=15 deg),
    the analytical formula must reproduce the FEA result of 105.3x
    (sigma_VM = 2622.14 kPa -> SF = sigma_yield / 2622.14 kPa = 105.27x).
    """
    T_ref     = np.array([_T_MAX])
    theta_ref = np.array([float(np.degrees(_GIMBAL))])   # 15°
    sf        = analytical_sf_lc3(T_ref, theta_ref)[0]

    sf_phase4 = AL_SY / 2622.14e3   # = 105.27×
    rel_err = abs(sf - sf_phase4) / sf_phase4
    assert rel_err < 0.001, (
        f"SF at reference condition: formula = {sf:.2f}×, "
        f"Phase 4 FEA = {sf_phase4:.2f}×, rel err = {rel_err*100:.3f}%"
    )


# ---------------------------------------------------------------------------
# 5. Median SF >> safety threshold (50th percentile of realistic flights)
# ---------------------------------------------------------------------------

def test_median_sf_far_above_threshold():
    """
    The median SF from N=2000 sampled flights should be >> 4× (the conservative
    engineering floor).  Typical flights (cant ≈ 2°, nominal thrust) give SF
    ≈ 400–500×; the median should be comfortably above 200×.
    """
    s      = _samples()
    sf_all = analytical_sf_lc3(s["thrust_peak_N"], s["theta_g_deg"])
    median = np.median(sf_all)
    assert median > 200.0, (
        f"Median SF = {median:.0f}× seems too low for cant-dominated flight; "
        f"expected > 200× (typical cant ≈ 2°)"
    )


# ---------------------------------------------------------------------------
# 6. 1st-percentile SF >> safety threshold (tail of distribution still safe)
# ---------------------------------------------------------------------------

def test_p1_sf_well_above_threshold():
    """
    Even the 1st-percentile SF (exceeded by 99% of flights) must be >>
    SAFETY_THRESHOLD = 4.  The unlucky tail (high thrust + large cant) should
    still have enormous margin to failure.
    """
    s      = _samples()
    sf_all = analytical_sf_lc3(s["thrust_peak_N"], s["theta_g_deg"])
    p1     = np.percentile(sf_all, 1.0)
    assert p1 > SAFETY_THRESHOLD * 10, (
        f"1st-percentile SF = {p1:.0f}× is not >> {SAFETY_THRESHOLD*10:.0f}× "
        f"(expected to be far above any meaningful engineering threshold)"
    )
