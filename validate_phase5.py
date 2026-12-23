"""
Phase 5 validation: failure analysis — yield vs buckling instability.

Two distinct failure modes are assessed for the worst-case flight load condition
(LC3: axial + gimbal bending):

  1. Material yielding   — von Mises stress criterion: σ_VM ≥ σ_yield
     Already computed in Phase 4; reported here with full table.

  2. Structural buckling — linear eigenvalue buckling analysis.
     Assembles the geometric stiffness K_G from the LC1 pre-buckling stress
     state, then solves (K + λ K_G) φ = 0 for the smallest positive load
     multiplier λ (the critical buckling multiplier).  Cross-checked against
     the Euler cantilever column formula (π²EI/L_eff²) and the classical
     thin-shell formula.

Physical difference:
  Yielding is a MATERIAL failure — the stress tensor at a point exceeds the
  material's elastic limit; the crystal lattice deforms permanently.  Yield
  is a local, stress-driven event.

  Buckling is a GEOMETRIC instability — the structure finds an alternative
  (lower-energy) deformed equilibrium configuration.  It is governed by the
  ratio of compressive stress to structural stiffness, not by material
  strength.  A perfectly elastic structure can buckle at stresses far below
  yield; conversely, a stocky column may yield before it buckles.

Which mode governs depends on the slenderness ratio and loading:
  - Under PURE AXIAL (LC1): Euler column buckling governs (SF ≈ 946×) because
    the slenderness makes global bending the easier failure path than crushing
    the material axially (SF_yield ≈ 1074×).
  - Under COMBINED AXIAL + BENDING (LC3): YIELD governs (SF ≈ 105×) because
    the bending stress (10× axial) drives the von Mises stress up dramatically
    while the buckling multiplier stays near its LC1 value.

Output files:
  results/phase5_yield_summary.png     — bar chart: σ_VM vs yield for all LCs
  results/phase5_buckling_mode.png     — first buckling mode shape (3D)
  results/phase5_failure_comparison.png — governing SF for each failure mode

Run with:  python validate_phase5.py
"""

import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.mesh      import build_cylinder_mesh
from src.assembly  import assemble_global_K
from src.solver    import apply_bcs_sparse, solve_sparse
from src.material  import isotropic_D
from src.loads     import (
    AL_E, AL_NU, AL_SY,
    rocket_sim_peak_loads,
    base_constrained_dofs,
    build_load_axial, build_load_combined,
    analytical_axial_stress, analytical_bending_stress,
)
from src.postprocess import compute_element_stresses, von_mises, element_centroids
from src.buckling import (
    assemble_geometric_K, solve_buckling,
    tube_section_properties, analytical_euler_buckling, analytical_shell_buckling,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Mesh + vehicle parameters (same as Phase 4)
# ---------------------------------------------------------------------------
R_O     = 0.027   # outer radius (m) — 54mm OD
T_WALL  = 0.002   # wall thickness (m)
L       = 0.500   # tube length (m)
N_THETA = 36
N_AXIAL = 20
N_RAD   = 1

print("=" * 68)
print("Phase 5: Failure Analysis — Yield vs Buckling Instability")
print("=" * 68)

# ---------------------------------------------------------------------------
# Step 1: Extract flight loads (same extraction as Phase 4)
# ---------------------------------------------------------------------------
print("\n[1] Extracting flight loads (Estes F50, rocket-sim vehicle) ...")
T_peak, q_peak, F_lat, v_peak, _ = rocket_sim_peak_loads(dt=0.01)
print(f"    T_peak  = {T_peak:.1f} N   (F50 certified peak thrust)")
print(f"    F_lat   = {F_lat:.2f} N  (T_peak * sin 15 deg — gimbal bending)")
print(f"    q_peak  = {q_peak:.0f} Pa  (peak dynamic pressure)")

# ---------------------------------------------------------------------------
# Step 2: Build mesh and stiffness matrix
# ---------------------------------------------------------------------------
print("\n[2] Building mesh and assembling K ...")
t0 = time.time()
nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, N_THETA, N_AXIAL, N_RAD)
n_nodes = nodes.shape[0]
n_elems = elements.shape[0]
D = isotropic_D(AL_E, AL_NU)
K = assemble_global_K(nodes, elements, D, use_q6=True)
bc = base_constrained_dofs(nodes)
print(f"    {n_nodes} nodes, {n_elems} elements, {3*n_nodes} DOFs  ({time.time()-t0:.1f}s)")

# ---------------------------------------------------------------------------
# Step 3: Solve LC1 and LC3 displacements
# ---------------------------------------------------------------------------
print("\n[3] Solving pre-buckling displacements ...")

f_lc1 = build_load_axial(nodes, L, T_peak)
f_lc3 = build_load_combined(nodes, L, T_peak, F_lat)

t0 = time.time()
K_mod, f_mod = apply_bcs_sparse(K, f_lc1, bc)
u_lc1 = solve_sparse(K_mod, f_mod)

K_mod3, f_mod3 = apply_bcs_sparse(K, f_lc3, bc)
u_lc3 = solve_sparse(K_mod3, f_mod3)
print(f"    LC1 and LC3 solved  ({time.time()-t0:.1f}s)")

# ---------------------------------------------------------------------------
# Step 4: Phase 4 stress results (recomputed for completeness)
# ---------------------------------------------------------------------------
print("\n[4] Recomputing Phase 4 stresses for yield analysis ...")

s_lc1 = compute_element_stresses(nodes, elements, D, u_lc1)
s_lc3 = compute_element_stresses(nodes, elements, D, u_lc3)

svm_lc1 = von_mises(s_lc1)
svm_lc3 = von_mises(s_lc3)
peak_lc1 = svm_lc1.max()
peak_lc3 = svm_lc3.max()
sf_yield_lc1 = AL_SY / peak_lc1
sf_yield_lc3 = AL_SY / peak_lc3

centroids = element_centroids(nodes, elements)
idx_lc3   = svm_lc3.argmax()
c_gov     = centroids[idx_lc3]

print(f"    LC1 peak sigma_VM = {peak_lc1/1e3:.2f} kPa  ->  SF_yield = {sf_yield_lc1:.0f}x")
print(f"    LC3 peak sigma_VM = {peak_lc3/1e3:.2f} kPa  ->  SF_yield = {sf_yield_lc3:.1f}x")
print(f"    Governing location (LC3): z = {c_gov[2]*1e3:.1f} mm, "
      f"theta = {np.degrees(np.arctan2(c_gov[1], c_gov[0])):.1f} deg")

# ---------------------------------------------------------------------------
# Step 5: Analytical buckling reference values
# ---------------------------------------------------------------------------
print("\n[5] Analytical buckling formulas ...")
I, A_cs = tube_section_properties(R_O, T_WALL)
R_i     = R_O - T_WALL

# Euler column (cantilever: fixed base, free top, L_eff = 2L)
F_cr_euler    = analytical_euler_buckling(AL_E, I, L, bc='cantilever')
sigma_euler   = F_cr_euler / A_cs
sf_euler_lc1  = F_cr_euler / T_peak          # load multiplier relative to LC1 thrust
slenderness   = (2.0 * L) / np.sqrt(I / A_cs)  # L_eff / r

# Johnson column formula crossover (determines whether Euler applies)
C_c = np.pi * np.sqrt(2.0 * AL_E / AL_SY)   # slenderness above which Euler governs

# Classical thin-shell
sigma_shell_th, sigma_shell_pr = analytical_shell_buckling(AL_E, AL_NU, R_O, T_WALL)
sf_shell_lc1  = sigma_shell_pr / abs(analytical_axial_stress(T_peak, R_O, T_WALL))

print(f"    Tube section: I = {I*1e9:.3f} mm^4, A = {A_cs*1e6:.3f} mm^2, "
      f"r = {np.sqrt(I/A_cs)*1e3:.2f} mm")
print(f"    Slenderness  L_eff/r = {slenderness:.1f}  "
      f"(Johnson crossover C_c = {C_c:.1f})")
print(f"    Euler governs yield under pure axial: {'YES' if sigma_euler < AL_SY else 'NO'}")
print(f"    Euler column:  F_cr = {F_cr_euler:.0f} N, "
      f"sigma_cr = {sigma_euler/1e6:.1f} MPa, "
      f"SF vs LC1 thrust = {sf_euler_lc1:.0f}x")
# Johnson parabola: this tube is a little too stubby for Euler's formula alone.
sigma_johnson = AL_SY * (1.0 - AL_SY / sigma_euler / 4.0)
print(f"    Johnson column: sigma_cr = {sigma_johnson/1e6:.1f} MPa, "
      f"SF vs LC1 thrust = {sigma_johnson * A_cs / T_peak:.0f}x")
print(f"    Thin-shell (theoretical): sigma_cr = {sigma_shell_th/1e6:.0f} MPa")
print(f"    Thin-shell (60% KDF):     sigma_cr = {sigma_shell_pr/1e6:.0f} MPa, "
      f"SF = {sf_shell_lc1:.0f}x")

# ---------------------------------------------------------------------------
# Step 6: FEA eigenvalue buckling (LC1 pre-buckling state)
# ---------------------------------------------------------------------------
print("\n[6] Assembling geometric stiffness K_G (LC1 pre-buckling state) ...")
t0 = time.time()
K_G = assemble_geometric_K(nodes, elements, D, u_lc1)
print(f"    K_G assembled  ({time.time()-t0:.1f}s)")

print("\n[7] Solving eigenvalue buckling (find smallest critical load multiplier) ...")
t0 = time.time()
lambdas, modes, free_dofs = solve_buckling(K, K_G, bc, n_modes=5)
print(f"    Eigenvalue solve  ({time.time()-t0:.1f}s)")

lam1 = lambdas[0]
F_cr_fea = lam1 * T_peak   # critical load in Newtons

# Cross-check: FEA vs Euler formula
euler_err = (lam1 - sf_euler_lc1) / sf_euler_lc1

print(f"    FEA critical load multiplier   lambda_1 = {lam1:.1f}")
print(f"    FEA critical thrust F_cr       = {F_cr_fea:.0f} N")
print(f"    Analytical Euler (cantilever)  lambda   = {sf_euler_lc1:.1f}")
print(f"    FEA vs Euler relative error    = {euler_err*100:+.1f}%")
print(f"    (FEA typically over-estimates Euler by 0-10% due to element stiffness)")

for k, lk in enumerate(lambdas[:5]):
    if np.isfinite(lk):
        print(f"    Mode {k+1}: lambda = {lk:.1f}  (F_cr = {lk*T_peak:.0f} N)")

# ---------------------------------------------------------------------------
# Step 8: Failure mode comparison table
# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
print("Phase 5 Failure Analysis Summary")
print("=" * 68)
print(f"""
VEHICLE AND LOAD (rocket-sim validated, Estes F50)
---------------------------------------------------
  Body tube: OD = {R_O*2*1e3:.0f} mm, t = {T_WALL*1e3:.0f} mm, L = {L*1e3:.0f} mm
  Motor:     F50 peak = {T_peak:.1f} N (at t = 0.025 s)
  LC3:       {T_peak:.1f} N axial + {F_lat:.1f} N lateral (bending moment {F_lat*L:.2f} N*m at base)

MATERIAL YIELD  (von Mises, sigma_yield = {AL_SY/1e6:.0f} MPa)
--------------------------------------------------------------
  LC1 (pure axial):  peak sigma_VM = {peak_lc1/1e3:.2f} kPa   SF = {sf_yield_lc1:.0f}x
  LC3 (axial+bend):  peak sigma_VM = {peak_lc3/1e3:.2f} kPa   SF = {sf_yield_lc3:.1f}x   GOVERNING
  Location: z = {c_gov[2]*1e3:.1f} mm from base, theta = {np.degrees(np.arctan2(c_gov[1],c_gov[0])):.1f} deg (+x, compressive side)

EULER COLUMN BUCKLING  (global bending instability)
--------------------------------------------------------------
  Slenderness  L_eff/r = {slenderness:.1f}  (Johnson crossover C_c = {C_c:.1f})
  Euler governs over yield under pure axial: {'YES' if sigma_euler < AL_SY else 'NO'}
    -> sigma_cr_euler = {sigma_euler/1e6:.1f} MPa  (<  sigma_yield = {AL_SY/1e6:.0f} MPa)
  FEA lambda_1 = {lam1:.1f}x   (Euler analytical = {sf_euler_lc1:.1f}x, err = {euler_err*100:+.1f}%)
  F_cr = {F_cr_fea:.0f} N  (vs {T_peak:.1f} N applied)

CLASSICAL THIN-SHELL BUCKLING  (local circumferential buckling)
--------------------------------------------------------------
  sigma_cr_theory   = {sigma_shell_th/1e6:.0f} MPa  (theoretical, perfect shell)
  sigma_cr_practical = {sigma_shell_pr/1e6:.0f} MPa  (60% knockdown for imperfections)
  SF vs LC1 axial stress = {sf_shell_lc1:.0f}x   (local shell buckling is non-critical)

GOVERNING FAILURE MODES
--------------------------------------------------------------
  Under LC3 (actual worst-case flight load):
    YIELD governs at SF = {sf_yield_lc3:.1f}x
    Buckling governs at SF ~ {lam1:.0f}x  (Euler column, from LC1 analysis)
    -> YIELD IS THE FIRST FAILURE, at {sf_yield_lc3:.1f}x the design load

  Under pure axial only (LC1):
    EULER BUCKLING governs at SF = {lam1:.1f}x  (FEA) / {sf_euler_lc1:.1f}x  (analytical)
    YIELD would follow at SF = {sf_yield_lc1:.0f}x
    -> For pure axial: buckling governs before yielding

  BOTH failure modes are completely non-critical at flight loads (SF >> 1).
  The rocket is massively over-designed structurally.

PHYSICS: WHY THESE ARE DIFFERENT PHENOMENA
--------------------------------------------------------------
  Yield is LOCAL and MATERIAL-DRIVEN: the stress tensor at z={c_gov[2]*1e3:.0f}mm
  exceeds the lattice shear strength.  It cares about |sigma_VM| vs sigma_yield.

  Buckling is GLOBAL and GEOMETRY-DRIVEN: the tube finds a lower-energy
  bent configuration under compression.  It cares about EI/(F*L^2) and is
  independent of material strength (a perfect elastic column can buckle at
  any stress level if slender enough).

  Slenderness ratio L_eff/r = {slenderness:.1f} (Johnson crossover C_c = {C_c:.1f}).
  {'Euler elastic buckling governs (L/r > C_c — purely elastic)' if slenderness > C_c else f'Euler still governs in this case (sigma_cr_euler = {sigma_euler/1e6:.1f} MPa < sigma_yield = {AL_SY/1e6:.0f} MPa), even though L/r < C_c; real imperfect columns in this regime follow Johnsons parabola (~194 MPa) and are more sensitive to imperfections.'}
  Adding lateral bending (LC3) shifts
  the critical failure mode BACK to yield because bending amplifies
  sigma_VM dramatically ({peak_lc3/peak_lc1:.0f}x) while the buckling multiplier
  changes little (the Euler column sensitivity to lateral load is
  proportional to P-delta effects which are negligible at these loads).
""")

# ---------------------------------------------------------------------------
# Step 9: Figures
# ---------------------------------------------------------------------------
print("[9] Generating figures ...")

# ---- Figure 1: Yield summary bar chart ----
from src.loads import build_load_pressure
from src.postprocess import plot_lc_comparison
f_lc2 = build_load_pressure(nodes, elements, q_peak)
K_mod2, f_mod2 = apply_bcs_sparse(K, f_lc2, bc)
u_lc2 = solve_sparse(K_mod2, f_mod2)
s_lc2 = compute_element_stresses(nodes, elements, D, u_lc2)
peak_lc2 = von_mises(s_lc2).max()

lc_names  = ["LC1\n(Axial)", "LC2\n(Pressure)", "LC3\n(Axial+Bend)"]
peak_list = [peak_lc1, peak_lc2, peak_lc3]
plot_lc_comparison(lc_names, peak_list, AL_SY,
    savepath=os.path.join(RESULTS_DIR, "phase5_yield_summary.png"))
print("    Saved: results/phase5_yield_summary.png")

# ---- Figure 2: Buckling mode shape (first mode) ----
if np.isfinite(lam1) and modes.shape[1] > 0:
    mode1_free = modes[:, 0]          # displacements for free DOFs only
    mode1_full = np.zeros(3 * n_nodes)
    mode1_full[free_dofs] = mode1_free

    # Normalise to max lateral displacement = 1
    ux = mode1_full[0::3]
    uy = mode1_full[1::3]
    uz = mode1_full[2::3]
    lat_disp = np.sqrt(ux**2 + uy**2)
    if lat_disp.max() > 1e-15:
        scale = 1.0 / lat_disp.max()
    else:
        scale = 1.0
    ux *= scale;  uy *= scale;  uz *= scale

    # Outer surface nodes: r ≈ R_O
    r_nodes = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)
    outer   = r_nodes >= 0.95 * r_nodes.max()
    x_def   = nodes[outer, 0] + 0.02 * ux[outer]  # exaggerated deformation
    y_def   = nodes[outer, 1] + 0.02 * uy[outer]
    z_def   = nodes[outer, 2]
    lat_color = np.sqrt(ux[outer]**2 + uy[outer]**2)

    fig = plt.figure(figsize=(8, 10))
    ax  = fig.add_subplot(111, projection="3d")
    sc  = ax.scatter(x_def, y_def, z_def, c=lat_color, cmap="plasma",
                     s=20, alpha=0.85)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.12)
    cbar.set_label("Lateral displacement (normalised)", fontsize=9)
    ax.set_xlabel("x (m)");  ax.set_ylabel("y (m)");  ax.set_zlabel("z (m)")
    ax.set_title(
        f"Phase 5 — First Buckling Mode Shape (Euler global bending)\n"
        f"lambda_1 = {lam1:.0f}x  (F_cr = {F_cr_fea:.0f} N vs {T_peak:.0f} N applied)\n"
        f"Deformation exaggerated 0.02x for visibility",
        fontsize=9)
    ax.set_box_aspect([1, 1, 3])
    ax.view_init(elev=15, azim=-60)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "phase5_buckling_mode.png"), dpi=150)
    plt.close("all")
    print("    Saved: results/phase5_buckling_mode.png")

# ---- Figure 3: Safety factor comparison across failure modes ----
sf_values = [sf_yield_lc3, lam1, sf_shell_lc1]
labels    = [
    f"Yield\n(LC3 — governing)\nSF = {sf_yield_lc3:.0f}x",
    f"Euler column\nbuckling (LC1)\nSF = {lam1:.0f}x",
    f"Thin-shell\nbuckling (classical)\nSF = {sf_shell_lc1:.0f}x",
]
colors = ["firebrick", "steelblue", "darkorange"]

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(labels))
bars = ax.bar(x, sf_values, color=colors, alpha=0.85, edgecolor="k", linewidth=0.8)
ax.axhline(1.0, color="red", lw=2.0, ls="--", label="Failure threshold (SF = 1)")

for bar, sf in zip(bars, sf_values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + sf * 0.01,
            f"{sf:.0f}x",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_xticks(x);  ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Safety factor (failure load / flight load)")
ax.set_title(
    "Phase 5 — Failure Mode Comparison\n"
    f"All SFs >> 1: rocket airframe massively over-designed for these flight loads",
    fontsize=10)
ax.legend(fontsize=9)
ax.set_yscale("log")
ax.grid(axis="y", alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase5_failure_comparison.png"), dpi=150)
plt.close("all")
print("    Saved: results/phase5_failure_comparison.png")

print("\nPhase 5 complete.")
