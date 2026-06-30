"""
Phase 4 validation: static structural analysis under real flight loads.

This script:
  1. Extracts peak load magnitudes from a 1-D rocket simulation using the
     rocket-sim validated vehicle (Estes F50 motor, 0.5 kg wet, 54mm OD).
  2. Assembles the body-tube mesh and global stiffness matrix (Q6 elements,
     same mesh as Phase 3).
  3. Solves three load cases:
       LC1 — peak axial thrust (pure compression)
       LC2 — peak dynamic pressure (external hoop pressure)
       LC3 — combined axial + bending from max gimbal deflection
  4. Computes the 3D stress field (von Mises at every element centroid).
  5. Outputs:
       results/phase4_lc1_stress_3d.png       outer-surface stress, LC1
       results/phase4_lc2_stress_3d.png       outer-surface stress, LC2
       results/phase4_lc3_stress_3d.png       outer-surface stress, LC3
       results/phase4_lc3_profile_axial.png   von Mises vs z, LC3
       results/phase4_lc3_profile_circ.png    stress around circumference at base
       results/phase4_comparison.png          bar chart across all three LCs
  6. Reports: which load case governs, where stress concentrates, safety
     factor against yield, and buckling preview vs Phase 5.

Run with:  python validate_phase4.py
(from the fea-structural-failure/ project root with venv activated)
"""

import os
import sys
import time

# Force UTF-8 output on Windows so Greek/math characters don't crash CP1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.mesh      import build_cylinder_mesh
from src.assembly  import assemble_global_K
from src.solver    import apply_bcs_sparse, solve_sparse
from src.material  import isotropic_D
from src.loads     import (
    AL_E, AL_NU, AL_SY,
    rocket_sim_peak_loads,
    base_constrained_dofs,
    build_load_axial,
    build_load_pressure,
    build_load_combined,
    analytical_axial_stress,
    analytical_bending_stress,
    analytical_hoop_stress,
    classical_buckling_stress,
)
from src.postprocess import (
    compute_element_stresses,
    von_mises,
    element_centroids,
    plot_stress_3d,
    plot_stress_axial_profile,
    plot_stress_circumferential,
    plot_lc_comparison,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Mesh parameters — rocket-sim validated vehicle (54mm OD body tube)
# R_o = 27mm from rocket-sim ref_diameter = 0.054m (body tube OD confirmed)
# t   = 2mm engineering choice; rocket-sim has no structural wall thickness
# ---------------------------------------------------------------------------
R_O     = 0.027    # outer radius  (m)  — 54mm OD
T_WALL  = 0.002    # wall thickness (m)
L       = 0.500    # tube length    (m)
N_THETA = 36
N_AXIAL = 20
N_RAD   = 1

print("=" * 65)
print("Phase 4: Static Structural Analysis Under Real Flight Loads")
print("=" * 65)

# ---------------------------------------------------------------------------
# Step 1: Extract peak loads from rocket simulation
# ---------------------------------------------------------------------------
print("\n[1] Extracting peak loads from 1-D rocket simulation ...")
t0 = time.time()
T_peak, q_peak, F_lat, v_peak, t_peak_q = rocket_sim_peak_loads(dt=0.01)
print(f"    Simulation complete ({time.time()-t0:.1f}s)")
print(f"    Peak thrust        T_peak  = {T_peak:.1f} N")
print(f"    Peak speed         v_peak  = {v_peak:.1f} m/s")
print(f"    Peak dyn. pressure q_peak  = {q_peak:.1f} Pa  (at t = {t_peak_q:.1f} s)")
print(f"    Gimbal lat. force  F_lat   = {F_lat:.2f} N  (T_max * sin 15°)")

# ---------------------------------------------------------------------------
# Step 2: Build mesh and global stiffness matrix
# ---------------------------------------------------------------------------
print("\n[2] Building mesh and assembling K (Q6 elements) ...")
t0 = time.time()

nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, N_THETA, N_AXIAL, N_RAD)
n_nodes  = nodes.shape[0]
n_elems  = elements.shape[0]
n_dof    = 3 * n_nodes

print(f"    Nodes: {n_nodes},  Elements: {n_elems},  DOFs: {n_dof}")

D  = isotropic_D(AL_E, AL_NU)
K  = assemble_global_K(nodes, elements, D, use_q6=True)
bc = base_constrained_dofs(nodes)
print(f"    Constrained DOFs (base ring): {len(bc)}")
print(f"    Free DOFs: {n_dof - len(bc)}")
print(f"    Assembly complete ({time.time()-t0:.1f}s)")

# ---------------------------------------------------------------------------
# Step 3: Build load vectors
# ---------------------------------------------------------------------------
print("\n[3] Building load vectors ...")

f_lc1 = build_load_axial(nodes, L, T_peak)
f_lc2 = build_load_pressure(nodes, elements, q_peak)
f_lc3 = build_load_combined(nodes, L, T_peak, F_lat)

print(f"    LC1 load check: Fz sum = {f_lc1.reshape(-1,3)[:,2].sum():.4f} N "
      f"  (expected -{T_peak:.1f})")
print(f"    LC2 load check: |F| = {np.linalg.norm(f_lc2):.4f} N")
print(f"    LC3 load check: Fz = {f_lc3.reshape(-1,3)[:,2].sum():.4f} N, "
      f"Fx = {f_lc3.reshape(-1,3)[:,0].sum():.4f} N  (expected {F_lat:.2f})")

# ---------------------------------------------------------------------------
# Step 4: Solve each load case
# ---------------------------------------------------------------------------
print("\n[4] Solving load cases ...")

solutions = {}
for name, f_vec in [("LC1", f_lc1), ("LC2", f_lc2), ("LC3", f_lc3)]:
    t0 = time.time()
    K_mod, f_mod = apply_bcs_sparse(K, f_vec, bc)
    u = solve_sparse(K_mod, f_mod)
    solutions[name] = u
    u_max = np.max(np.abs(u))
    print(f"    {name}: solved in {time.time()-t0:.1f}s,  "
          f"max displacement = {u_max*1e6:.3f} µm")

# ---------------------------------------------------------------------------
# Step 5: Compute stresses
# ---------------------------------------------------------------------------
print("\n[5] Computing element centroid stresses ...")
stresses = {}
peak_svm = {}
for name, u in solutions.items():
    t0 = time.time()
    s = compute_element_stresses(nodes, elements, D, u)
    stresses[name] = s
    svm  = von_mises(s)
    peak_svm[name] = svm.max()
    idx_max = svm.argmax()
    c = element_centroids(nodes, elements)
    print(f"    {name}: peak σ_VM = {svm.max()/1e3:.2f} kPa "
          f"at element {idx_max}  "
          f"(z = {c[idx_max,2]*1e3:.1f} mm, "
          f"θ = {np.degrees(np.arctan2(c[idx_max,1],c[idx_max,0])):.1f}°)")
    print(f"           σ_zz range = [{s[:,2].min()/1e3:.2f}, {s[:,2].max()/1e3:.2f}] kPa")
    print(f"           elapsed: {time.time()-t0:.1f}s")

# ---------------------------------------------------------------------------
# Step 6: Analytical cross-checks
# ---------------------------------------------------------------------------
print("\n[6] Analytical cross-checks ...")

sigma_z_analytic  = analytical_axial_stress(T_peak, R_O, T_WALL)
sigma_b_analytic  = analytical_bending_stress(F_lat, L, R_O, T_WALL)
sigma_h_analytic  = analytical_hoop_stress(q_peak, R_O, T_WALL)
s_cr_th, s_cr_pr  = classical_buckling_stress(AL_E, AL_NU, R_O, T_WALL)

print(f"    LC1 axial stress σ_z:")
print(f"      Analytical = {sigma_z_analytic/1e3:.2f} kPa")
s_lc1 = stresses["LC1"]
print(f"      FEA mean   = {s_lc1[:,2].mean()/1e3:.2f} kPa  "
      f"(rel. err = {abs(s_lc1[:,2].mean()-sigma_z_analytic)/abs(sigma_z_analytic)*100:.2f}%)")

print(f"    LC2 hoop stress σ_θθ (thin-wall):")
print(f"      Analytical ≈ {sigma_h_analytic/1e3:.2f} kPa")
# FEA hoop ≈ σ_xx or σ_yy on the outer surface, sign depends on orientation
s_lc2 = stresses["LC2"]
# At θ=0, hoop direction is y; at θ=90°, hoop is x.  Use σ_VM as proxy.
print(f"      FEA peak σ_VM = {von_mises(s_lc2).max()/1e3:.2f} kPa")

print(f"    LC3 bending stress amplitude at z=0:")
print(f"      Analytical = ±{sigma_b_analytic/1e3:.2f} kPa")
s_lc3 = stresses["LC3"]
print(f"      FEA σ_zz range at base ≈ [{s_lc3[:,2].min()/1e3:.2f}, "
      f"{s_lc3[:,2].max()/1e3:.2f}] kPa")

print(f"\n    Buckling preview (thin-shell axial, Timoshenko 1961):")
print(f"      σ_cr_theory   = {s_cr_th/1e9:.3f} GPa")
print(f"      σ_cr_practical (60% KDF) = {s_cr_pr/1e9:.3f} GPa")
print(f"      Axial stress under LC1   = {abs(sigma_z_analytic)/1e3:.2f} kPa")
sf_buckle = s_cr_pr / abs(sigma_z_analytic)
print(f"      Buckling safety factor   = {sf_buckle:.0f}×")

# ---------------------------------------------------------------------------
# Step 7: Safety factors
# ---------------------------------------------------------------------------
print("\n[7] Safety factors against yield (σ_yield = {:.0f} MPa) ...".format(
    AL_SY / 1e6))
lc_names    = ["LC1\n(Axial)", "LC2\n(Pressure)", "LC3\n(Axial+Bend)"]
peak_list   = [peak_svm["LC1"], peak_svm["LC2"], peak_svm["LC3"]]
for name, psv in zip(["LC1", "LC2", "LC3"], peak_list):
    sf = AL_SY / psv
    print(f"    {name}: peak σ_VM = {psv/1e3:.2f} kPa  →  SF_yield = {sf:.0f}×")

governing = max(solutions.keys(), key=lambda k: peak_svm[k])
print(f"\n    Governing load case: {governing}  "
      f"(peak σ_VM = {peak_svm[governing]/1e3:.2f} kPa)")

# ---------------------------------------------------------------------------
# Step 8: Produce all figures
# ---------------------------------------------------------------------------
print("\n[8] Generating figures ...")

for tag, name, title_suffix in [
        ("lc1", "LC1", "LC1: Pure Axial Thrust (T={:.0f} N)".format(T_peak)),
        ("lc2", "LC2", "LC2: External Pressure (q={:.0f} Pa)".format(q_peak)),
        ("lc3", "LC3",
         "LC3: Axial + Gimbal Bending "
         "(T={:.0f}N, F_lat={:.1f}N)".format(T_peak, F_lat)),
]:
    plot_stress_3d(
        nodes, elements, stresses[name],
        title=f"Phase 4 — {title_suffix}\nVon Mises stress (outer surface)",
        savepath=os.path.join(RESULTS_DIR, f"phase4_{tag}_stress_3d.png"),
    )
    print(f"    Saved: results/phase4_{tag}_stress_3d.png")

# Axial profile for LC3
plot_stress_axial_profile(
    nodes, elements, stresses["LC3"],
    title="Phase 4 LC3 (Axial+Bending) — Von Mises vs Axial Position",
    savepath=os.path.join(RESULTS_DIR, "phase4_lc3_profile_axial.png"),
)
print("    Saved: results/phase4_lc3_profile_axial.png")

# Circumferential distribution at z ≈ 0 (first element layer)
z_base = elements[:N_THETA].mean()  # centroid z of first layer
centroids_all = element_centroids(nodes, elements)
z_first_layer = centroids_all[:N_THETA, 2].mean()

plot_stress_circumferential(
    nodes, elements, stresses["LC3"],
    z_target=z_first_layer,
    title="Phase 4 LC3 — Stress at Base (z ≈ {:.1f} mm)".format(z_first_layer*1e3),
    savepath=os.path.join(RESULTS_DIR, "phase4_lc3_profile_circ.png"),
)
print("    Saved: results/phase4_lc3_profile_circ.png")

# Summary comparison bar chart
plot_lc_comparison(
    lc_names, peak_list, AL_SY,
    savepath=os.path.join(RESULTS_DIR, "phase4_comparison.png"),
)
print("    Saved: results/phase4_comparison.png")

# ---------------------------------------------------------------------------
# Step 9: Governing physics summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("Phase 4 Summary")
print("=" * 65)
print(f"""
LOAD CASES
----------
  LC1 (Axial thrust):   F = {T_peak:.0f} N downward at top ring
  LC2 (Dyn. pressure):  q = {q_peak:.0f} Pa inward on outer surface
  LC3 (Axial+Bending):  F_z = {T_peak:.0f} N + F_lat = {F_lat:.1f} N at top ring
                         → bending M_max = F_lat × L = {F_lat*L:.2f} N·m at base

PEAK STRESSES
-------------
  LC1: {peak_svm['LC1']/1e3:.2f} kPa   (uniform around circumference)
  LC2: {peak_svm['LC2']/1e3:.2f} kPa   (hoop compression, ≈ symmetric)
  LC3: {peak_svm['LC3']/1e3:.2f} kPa   ← GOVERNING (≈{peak_svm['LC3']/peak_svm['LC1']:.1f}× LC1)

  Governing stress location: z ≈ 0 (motor mount / base), on the +x face
  (where axial compression and bending compression ADD constructively).

STRESS vs YIELD
---------------
  σ_yield (Al 6061-T6) = {AL_SY/1e6:.0f} MPa
  LC3 peak σ_VM        = {peak_svm['LC3']/1e3:.2f} kPa
  Safety factor         = {AL_SY/peak_svm['LC3']:.0f}×   (yield is completely non-critical)

BUCKLING PREVIEW (Phase 5 preview)
------------------------------------
  Classical thin-shell σ_cr = {s_cr_th/1e9:.2f} GPa (theoretical)
                             = {s_cr_pr/1e9:.2f} GPa (60% knockdown)
  Applied axial stress      = {abs(sigma_z_analytic)/1e3:.2f} kPa
  Buckling safety factor    ≈ {sf_buckle:.0f}×

  → Neither yield NOR classical buckling is critical for these flight loads.
    The rocket's body tube is MASSIVELY over-designed for its actual loads.
    Phase 5 will compute the FEA eigenvalue buckling load for confirmation.

WHY BENDING GOVERNS
--------------------
  σ_bending (analytical) = {sigma_b_analytic/1e3:.2f} kPa  ≈ {sigma_b_analytic/abs(sigma_z_analytic):.1f}× σ_axial
  The moment arm L = {L*1e3:.0f} mm amplifies the {F_lat:.1f} N gimbal force by {L:.2f} m,
  producing a bending moment of {F_lat*L:.2f} N·m that dominates pure compression.
  This is the general rule for slender thin-walled columns: bending (from
  even small lateral forces or imperfections) produces the governing stress.
""")
print("Phase 4 complete.")
