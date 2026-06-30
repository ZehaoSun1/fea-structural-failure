"""
Spot-check: validate the Phase 6 analytical SF formula against the actual
Phase 4 FEA solver at off-reference (T, theta_g) conditions drawn from the
real Phase 6 sample distribution (not just the single calibration point).

Procedure
---------
1. Re-draw the exact same Phase 6 sample population (same seed/config).
2. Pick concrete (T, theta_g) conditions from that population:
     - one near the typical case (theta_g close to the 2 deg cant mean)
     - one near the low-percentile SF tail (high gimbal / high thrust)
     - one extra point further out in the tail for good measure
3. For each, build the LC3 load vector with build_load_combined() and run
   it through the REAL FEA pipeline (same mesh/assembly/solver as Phase 4/5)
   to get the true FEA peak von Mises stress and SF.
4. Compare against analytical_sf_lc3(T, theta_g) and report % error.

This does NOT touch the calibration constant -- it is a pass/fail check.
"""

import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.mesh      import build_cylinder_mesh
from src.assembly  import assemble_global_K
from src.solver    import apply_bcs_sparse, solve_sparse
from src.material  import isotropic_D
from src.loads     import AL_E, AL_NU, AL_SY, base_constrained_dofs, build_load_combined
from src.postprocess import compute_element_stresses, von_mises, element_centroids
from src.uncertainty import FlightUncertaintyConfig, sample_flight_loads, analytical_sf_lc3

R_O, T_WALL, L = 0.027, 0.002, 0.500
N_THETA, N_AXIAL, N_RAD = 36, 20, 1

print("=" * 68)
print("Phase 6 spot-check: analytical SF formula vs real FEA solver")
print("=" * 68)

# ---------------------------------------------------------------------------
# Step 1: re-draw the exact Phase 6 sample population
# ---------------------------------------------------------------------------
cfg = FlightUncertaintyConfig(n_sims=2000, seed=42)
samples = sample_flight_loads(cfg)
T_s, theta_s = samples["thrust_peak_N"], samples["theta_g_deg"]
sf_s = analytical_sf_lc3(T_s, theta_s)

# Pick concrete conditions from the real sample population:
#  A) "typical" — sample closest to theta_g = 2.0 deg (cant mean)
idx_typical = np.argmin(np.abs(theta_s - 2.0))
#  B) "tail" — sample at/near the 1st percentile of SF (worst realistic case)
p1 = np.percentile(sf_s, 1)
idx_tail = np.argmin(np.abs(sf_s - p1))
#  C) "deep tail" — the single worst SF in the whole 2000-sample population
idx_deep = np.argmin(sf_s)

cases = [
    ("Typical (theta_g~2 deg cant mean)", idx_typical),
    ("Tail (~P1 of SF distribution)",      idx_tail),
    ("Deep tail (worst of 2000 samples)",  idx_deep),
]

print("\nSelected spot-check conditions (drawn from the actual sample pop.):")
for label, idx in cases:
    print(f"  {label}: T = {T_s[idx]:.3f} N, theta_g = {theta_s[idx]:.3f} deg, "
          f"analytical SF = {sf_s[idx]:.2f}x")

# ---------------------------------------------------------------------------
# Step 2: build mesh + assemble K ONCE (geometry/material unchanged)
# ---------------------------------------------------------------------------
print("\n[Setup] Building mesh and assembling global K ...")
t0 = time.time()
nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, N_THETA, N_AXIAL, N_RAD)
D = isotropic_D(AL_E, AL_NU)
K = assemble_global_K(nodes, elements, D, use_q6=True)
bc = base_constrained_dofs(nodes)
centroids = element_centroids(nodes, elements)
print(f"  {nodes.shape[0]} nodes, {elements.shape[0]} elements "
      f"({time.time()-t0:.1f}s)")

# ---------------------------------------------------------------------------
# Step 3: run each spot-check condition through the REAL FEA solver
# ---------------------------------------------------------------------------
print("\n[Solve] Running each condition through the real FEA pipeline ...\n")

results = []
for label, idx in cases:
    T = float(T_s[idx])
    theta_g_deg = float(theta_s[idx])
    F_lat = T * np.sin(np.radians(theta_g_deg))

    t0 = time.time()
    f_vec = build_load_combined(nodes, L, T, F_lat)
    K_mod, f_mod = apply_bcs_sparse(K, f_vec, bc)
    u = solve_sparse(K_mod, f_mod)
    s = compute_element_stresses(nodes, elements, D, u)
    svm = von_mises(s)
    peak = svm.max()
    idx_max = svm.argmax()
    c = centroids[idx_max]
    sf_fea = AL_SY / peak
    sf_ana = analytical_sf_lc3(np.array([T]), np.array([theta_g_deg]))[0]
    pct_err = (sf_ana - sf_fea) / sf_fea * 100.0

    results.append((label, T, theta_g_deg, sf_fea, sf_ana, pct_err, c))

    print(f"  {label}")
    print(f"    T = {T:.3f} N, theta_g = {theta_g_deg:.3f} deg "
          f"(F_lat = {F_lat:.3f} N)")
    print(f"    FEA peak sigma_VM = {peak/1e3:.2f} kPa at "
          f"z = {c[2]*1e3:.1f} mm, theta = "
          f"{np.degrees(np.arctan2(c[1], c[0])):.1f} deg")
    print(f"    SF_FEA        = {sf_fea:.2f}x")
    print(f"    SF_analytical = {sf_ana:.2f}x")
    print(f"    % error (analytical vs FEA) = {pct_err:+.2f}%")
    print(f"    solved in {time.time()-t0:.1f}s\n")

# ---------------------------------------------------------------------------
# Step 4: summary table
# ---------------------------------------------------------------------------
print("=" * 68)
print("Summary")
print("=" * 68)
print(f"{'Case':38s} {'T (N)':>8s} {'theta_g':>8s} {'SF_FEA':>9s} {'SF_ana':>9s} {'err%':>8s}")
for label, T, theta_g_deg, sf_fea, sf_ana, pct_err, c in results:
    print(f"{label:38s} {T:8.2f} {theta_g_deg:8.2f} {sf_fea:9.2f} {sf_ana:9.2f} {pct_err:+8.2f}")

max_err = max(abs(r[5]) for r in results)
print(f"\nMax |error| across spot-checks: {max_err:.2f}%")
