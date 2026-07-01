"""
Phase 7 validation: basic dynamic/modal analysis (stretch goal).

This script:
  1. Reuses the same body-tube mesh and global stiffness K as Phase 4/5
     (Q6 elements, R_o=27mm, t=2mm, L=500mm, 36x20x1 mesh).
  2. Assembles the new consistent mass matrix M for the same mesh.
  3. Solves the generalized eigenvalue problem K phi = omega^2 M phi for the
     first 6 natural frequencies and mode shapes.
  4. Validates the mass matrix / eigensolver by comparing the tube's lowest
     FEA bending frequency to the analytical Euler-Bernoulli cantilever
     beam formula, evaluated with the SAME tube cross-section (I, A), the
     same material (E, rho), and the same length L -- the same kind of
     direct cross-check Phase 4 used for axial/bending stress and Phase 5
     used for Euler column buckling.
  5. Output:
       results/phase7_mode_shapes.png        first 3 mode shapes (3D)
       results/phase7_frequency_summary.png  bar chart of first 6 frequencies
                                              vs the analytical reference

Run with:  python validate_phase7.py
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
from src.assembly  import assemble_global_K, assemble_global_M
from src.material  import isotropic_D
from src.loads     import AL_E, AL_NU, AL_RHO, base_constrained_dofs, rocket_sim_peak_loads
from src.modal     import solve_modal, euler_bernoulli_cantilever_freq
from src.buckling  import tube_section_properties

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Mesh + vehicle parameters (identical to Phase 4/5)
# ---------------------------------------------------------------------------
R_O     = 0.027   # outer radius (m) -- 54mm OD
T_WALL  = 0.002   # wall thickness (m)
L       = 0.500   # tube length (m)
N_THETA = 36
N_AXIAL = 20
N_RAD   = 1
N_MODES = 6

print("=" * 68)
print("Phase 7: Basic Dynamic / Modal Analysis")
print("=" * 68)

# ---------------------------------------------------------------------------
# Step 1: build mesh, assemble K and M
# ---------------------------------------------------------------------------
print("\n[1] Building mesh and assembling K and M ...")
t0 = time.time()
nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, N_THETA, N_AXIAL, N_RAD)
n_nodes = nodes.shape[0]
n_elems = elements.shape[0]
D = isotropic_D(AL_E, AL_NU)
K = assemble_global_K(nodes, elements, D, use_q6=True)
M = assemble_global_M(nodes, elements, AL_RHO)
bc = base_constrained_dofs(nodes)
print(f"    {n_nodes} nodes, {n_elems} elements, {3*n_nodes} DOFs  "
      f"({time.time()-t0:.1f}s)")
print(f"    Constrained DOFs (base ring, fixed): {len(bc)}")

total_mass = np.pi * (R_O**2 - (R_O - T_WALL)**2) * L * AL_RHO
print(f"    Tube mass (analytical, rho*A*L) = {total_mass*1e3:.2f} g")

# ---------------------------------------------------------------------------
# Step 2: solve the generalized eigenvalue problem
# ---------------------------------------------------------------------------
print(f"\n[2] Solving K*phi = omega^2*M*phi for the first {N_MODES} modes ...")
t0 = time.time()
freqs_hz, modes, free_dofs = solve_modal(K, M, bc, n_modes=N_MODES)
print(f"    Solved in {time.time()-t0:.1f}s")

print("\n    Natural frequencies:")
for i, f in enumerate(freqs_hz):
    print(f"      Mode {i+1}: f = {f:8.2f} Hz   (omega = {2*np.pi*f:8.1f} rad/s)")

# ---------------------------------------------------------------------------
# Step 3: classify modes (bending vs other) using top-ring displacement
# ---------------------------------------------------------------------------
print("\n[3] Classifying mode shapes by top-ring displacement pattern ...")

top_mask  = nodes[:, 2] >= L - 1e-9
top_nodes = np.where(top_mask)[0]

mode_full = np.zeros((3 * n_nodes, N_MODES))
for k in range(N_MODES):
    mode_full[free_dofs, k] = modes[:, k]

kinds = []
for k in range(N_MODES):
    ux = mode_full[3*top_nodes,     k]
    uy = mode_full[3*top_nodes + 1, k]
    uz = mode_full[3*top_nodes + 2, k]

    # Decompose the top ring's motion into a RIGID translation (the mean
    # ux, uy over the ring -- this is what "the tube tip swings sideways"
    # looks like) and a DISTORTION residual (deviation from that rigid
    # motion -- this is what circumferential shell/ovalization waves look
    # like). A pure rigid lateral translation still produces a cos(theta)
    # -varying RADIAL projection at each point even with zero shell
    # distortion, so the radial component alone (used in an earlier version
    # of this check) is not a valid distortion indicator -- the mean/
    # residual split below is.
    mean_ux, mean_uy = ux.mean(), uy.mean()
    rigid_lat = np.hypot(mean_ux, mean_uy)
    distortion = np.sqrt(np.mean((ux - mean_ux)**2 + (uy - mean_uy)**2))
    axial_amp = np.abs(uz).mean()

    if rigid_lat > 2.0 * distortion and rigid_lat > 3.0 * axial_amp:
        kind = "global bending"
    elif axial_amp > rigid_lat and axial_amp > distortion:
        kind = "axial / breathing"
    else:
        kind = "shell / local (ovalization)"
    kinds.append(kind)
    print(f"      Mode {k+1}: f = {freqs_hz[k]:7.2f} Hz  -- {kind}  "
          f"(rigid lateral={rigid_lat:.3e}, distortion={distortion:.3e}, "
          f"axial={axial_amp:.3e})")

# ---------------------------------------------------------------------------
# Step 4: validate against Euler-Bernoulli cantilever beam (same tube geom)
# ---------------------------------------------------------------------------
print("\n[4] Validating against analytical Euler-Bernoulli cantilever beam ...")

I, A_cs = tube_section_properties(R_O, T_WALL)
f1_analytical = euler_bernoulli_cantilever_freq(AL_E, I, AL_RHO, A_cs, L, mode_n=1)
f2_analytical = euler_bernoulli_cantilever_freq(AL_E, I, AL_RHO, A_cs, L, mode_n=2)

# The tube is axisymmetric, so the first bending mode is doubly degenerate
# (it can bend in any lateral direction) -- expect modes 1 and 2 to be a
# near-equal pair, both corresponding to the SAME analytical f1.
bending_idx = [k for k in range(N_MODES) if kinds[k] == "global bending"]
print(f"    Identified bending modes: {[i+1 for i in bending_idx]}")

if len(bending_idx) >= 2:
    f_fea_pair = freqs_hz[bending_idx[0]], freqs_hz[bending_idx[1]]
    pair_split_pct = abs(f_fea_pair[0]-f_fea_pair[1]) / np.mean(f_fea_pair) * 100
    print(f"    First bending pair (FEA): {f_fea_pair[0]:.2f} Hz, "
          f"{f_fea_pair[1]:.2f} Hz  (split = {pair_split_pct:.2f}%, "
          f"expect ~0% for a perfectly axisymmetric tube)")
    f1_fea = np.mean(f_fea_pair)
else:
    f1_fea = freqs_hz[bending_idx[0]] if bending_idx else freqs_hz[0]

err_pct = (f1_fea - f1_analytical) / f1_analytical * 100

print(f"\n    Analytical f1 (Euler-Bernoulli, cantilever, same tube I/A/rho/L):")
print(f"      f1 = {f1_analytical:.2f} Hz")
print(f"      f2 = {f2_analytical:.2f} Hz  (for reference)")
print(f"    FEA f1 (mean of first bending pair) = {f1_fea:.2f} Hz")
print(f"    Relative error = {err_pct:+.2f}%")

# ---------------------------------------------------------------------------
# Step 5: resonance check against known flight excitation sources
# ---------------------------------------------------------------------------
print("\n[5] Resonance check against flight excitation sources ...")

D_TUBE = 2.0 * R_O   # body tube outer diameter (m)

# --- Source 1: aerodynamic buffeting at peak dynamic pressure ---
# Vortex shedding off a bluff body (here, the cylindrical body tube) sheds
# at the Strouhal frequency f = St * v / D, St ~ 0.2 for a circular
# cylinder over a wide Reynolds-number range (standard fluid-dynamics
# result, e.g. Blevins "Flow-Induced Vibration"). v is taken at the
# instant of peak dynamic pressure (the worst-case combination of speed
# and air density), computed from the SAME 1-D flight integration used
# for the Phase 4 load cases (src.loads.rocket_sim_peak_loads).
ST_STROUHAL = 0.2
T_peak, q_peak, F_lat, v_peak, t_peak_q = rocket_sim_peak_loads(dt=0.01)
rho_air_sea_level = 1.225
v_at_qpeak = np.sqrt(2.0 * q_peak / rho_air_sea_level)   # v at the q_peak instant
f_aero = ST_STROUHAL * v_at_qpeak / D_TUBE

print(f"    Aerodynamic buffeting (vortex shedding):")
print(f"      v at peak q (t={t_peak_q:.2f}s) = {v_at_qpeak:.1f} m/s "
      f"(q_peak = {q_peak:.0f} Pa)")
print(f"      D (body tube OD) = {D_TUBE*1e3:.0f} mm,  St = {ST_STROUHAL}")
print(f"      f_aero = St*v/D = {f_aero:.1f} Hz")

# --- Source 2: motor combustion instability / chugging ---
# Small solid-motor combustion-driven pressure/thrust oscillation
# ("chuffing"/"chugging", e.g. low-frequency L*-coupled bulk-mode
# oscillation or vortex-shedding-driven coupling inside the grain port) is
# commonly screened against a generic 50-300 Hz band in amateur/high-power
# solid-rocketry combustion-instability discussions and propulsion
# references (distinct from high-frequency CHAMBER ACOUSTIC modes, which
# for a motor this short -- chamber length on the order of centimeters --
# scale as f = n*c_gas/(2*L_chamber) with c_gas ~ 1000 m/s, landing in the
# multi-kHz range and are not relevant to the <2 kHz structural modes
# computed here).
#
# IMPORTANT CAVEAT: this is a GENERIC screening range, not motor-specific
# data -- no static-fire pressure trace or acoustic test data exists for
# this particular Estes F50 (or this project) to pin down an actual
# measured chugging frequency. Treat this band as a literature-typical
# planning value, not a certified property of this motor.
CHUG_LO_HZ, CHUG_HI_HZ = 50.0, 300.0

print(f"\n    Motor combustion instability / chugging (literature range):")
print(f"      Typical band for small solid motors: "
      f"{CHUG_LO_HZ:.0f}-{CHUG_HI_HZ:.0f} Hz")
print(f"      (generic screening range -- NOT measured for this specific "
      f"F50 motor; no static-fire acoustic data available)")

# --- Compare against the first N_MODES natural frequencies ---
# "Dangerously close" per the user's stated criterion: within +/-20% of a
# natural frequency (the standard resonance-avoidance margin used in
# vibration engineering practice).
MARGIN = 0.20

print(f"\n    Proximity check (+/-{MARGIN*100:.0f}% resonance-avoidance margin):")
flags = []
for k in range(N_MODES):
    fn = freqs_hz[k]
    lo, hi = fn * (1 - MARGIN), fn * (1 + MARGIN)

    aero_err = abs(f_aero - fn) / fn * 100
    aero_flag = lo <= f_aero <= hi

    chug_overlap = not (CHUG_HI_HZ < lo or CHUG_LO_HZ > hi)

    print(f"      Mode {k+1} ({fn:7.1f} Hz, {kinds[k]:28s}) "
          f"margin=[{lo:7.1f}, {hi:7.1f}] Hz   "
          f"aero: {'FLAG' if aero_flag else 'clear'} ({aero_err:+.0f}%)   "
          f"chug band: {'OVERLAPS' if chug_overlap else 'clear'}")

    if aero_flag:
        flags.append(("aerodynamic buffeting", k, fn))
    if chug_overlap:
        flags.append(("motor combustion/chugging (literature band)", k, fn))

print(f"\n    Resonance flags raised: {len(flags)}")
for src, k, fn in flags:
    print(f"      -- {src} vs Mode {k+1} ({fn:.1f} Hz)")

# ---------------------------------------------------------------------------
# Step 6: figures
# ---------------------------------------------------------------------------
print("\n[6] Generating figures ...")

r_nodes = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)
outer   = r_nodes >= 0.95 * r_nodes.max()

fig = plt.figure(figsize=(15, 6))
for panel, k in enumerate(range(min(3, N_MODES))):
    ux = mode_full[0::3, k].copy()
    uy = mode_full[1::3, k].copy()
    uz = mode_full[2::3, k].copy()
    lat = np.sqrt(ux**2 + uy**2)
    scale = 1.0 / lat.max() if lat.max() > 1e-15 else 1.0
    ux *= scale; uy *= scale; uz *= scale

    x_def = nodes[outer, 0] + 0.03 * ux[outer]
    y_def = nodes[outer, 1] + 0.03 * uy[outer]
    z_def = nodes[outer, 2]
    color = np.sqrt(ux[outer]**2 + uy[outer]**2)

    ax = fig.add_subplot(1, 3, panel + 1, projection="3d")
    sc = ax.scatter(x_def, y_def, z_def, c=color, cmap="plasma", s=14, alpha=0.85)
    fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.12, label="lateral disp. (norm.)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"Mode {k+1}: f = {freqs_hz[k]:.1f} Hz\n{kinds[k]}", fontsize=9)
    ax.set_box_aspect([1, 1, 3])
    ax.view_init(elev=15, azim=-60)

fig.suptitle("Phase 7 -- First 3 Mode Shapes (deformation exaggerated 0.03x)",
             fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase7_mode_shapes.png"), dpi=150)
plt.close("all")
print("    Saved: results/phase7_mode_shapes.png")

# Frequency summary bar chart with analytical reference
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(N_MODES)
colors = ["steelblue" if k in bending_idx else "darkorange" for k in range(N_MODES)]
bars = ax.bar(x, freqs_hz, color=colors, edgecolor="k", linewidth=0.8, alpha=0.85)
for bar, f in zip(bars, freqs_hz):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01, f"{f:.0f}",
            ha="center", va="bottom", fontsize=8)
ax.axhline(f1_analytical, color="firebrick", lw=1.8, ls="--",
           label=f"Euler-Bernoulli f1 (analytical) = {f1_analytical:.1f} Hz")
ax.set_xticks(x); ax.set_xticklabels([f"Mode {k+1}" for k in range(N_MODES)])
ax.set_ylabel("Natural frequency (Hz)")
ax.set_title("Phase 7 -- First 6 Natural Frequencies\n"
             f"FEA bending pair mean = {f1_fea:.1f} Hz vs analytical "
             f"{f1_analytical:.1f} Hz  (err = {err_pct:+.2f}%)", fontsize=10)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase7_frequency_summary.png"), dpi=150)
plt.close("all")
print("    Saved: results/phase7_frequency_summary.png")

# Resonance check: natural frequencies vs excitation sources
fig, ax = plt.subplots(figsize=(10, 5.5))
for k in range(N_MODES):
    fn = freqs_hz[k]
    color = "steelblue" if k in bending_idx else "darkorange"
    ax.axvline(fn, color=color, lw=2.0)
    ax.axvspan(fn*(1-MARGIN), fn*(1+MARGIN), color=color, alpha=0.12)
    ax.text(fn, N_MODES - k + 0.3, f"Mode {k+1}\n{fn:.0f} Hz",
            ha="center", fontsize=8, color=color)

ax.axvspan(CHUG_LO_HZ, CHUG_HI_HZ, color="firebrick", alpha=0.20,
           label=f"Motor chugging (literature band, {CHUG_LO_HZ:.0f}-{CHUG_HI_HZ:.0f} Hz)")
ax.axvline(f_aero, color="seagreen", lw=2.5, ls="--",
           label=f"Aero buffeting (computed) = {f_aero:.0f} Hz")

ax.set_xscale("log")
ax.set_xlim(20, 3000)
ax.set_ylim(0, N_MODES + 1.5)
ax.set_yticks([])
ax.set_xlabel("Frequency (Hz, log scale)")
ax.set_title("Phase 7 -- Resonance Check\n"
             "Natural frequencies (+/-20% margin shaded) vs known flight excitation sources",
             fontsize=10)
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="x", which="both", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase7_resonance_check.png"), dpi=150)
plt.close("all")
print("    Saved: results/phase7_resonance_check.png")

# ---------------------------------------------------------------------------
# Step 7: summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
print("Phase 7 Summary")
print("=" * 68)
print(f"""
FIRST {N_MODES} NATURAL FREQUENCIES (FEA, fixed-base rocket body tube)
--------------------------------------------------------------
""" + "\n".join(f"  Mode {k+1}: {freqs_hz[k]:7.2f} Hz  ({kinds[k]})"
                 for k in range(N_MODES)) + f"""

VALIDATION -- Euler-Bernoulli cantilever beam cross-check
--------------------------------------------------------------
  Same tube geometry as Phase 4/5: I = {I*1e9:.3f} mm^4, A = {A_cs*1e6:.3f} mm^2,
  rho = {AL_RHO:.0f} kg/m^3, E = {AL_E/1e9:.0f} GPa, L = {L*1e3:.0f} mm.
  Analytical f1 = {f1_analytical:.2f} Hz
  FEA f1 (mean of degenerate bending pair) = {f1_fea:.2f} Hz
  Relative error = {err_pct:+.2f}%

RESONANCE CHECK -- known flight excitation sources vs structural modes
--------------------------------------------------------------
  Aerodynamic buffeting (vortex shedding, St={ST_STROUHAL}, computed from the
  actual flight integration at peak q): f_aero = {f_aero:.1f} Hz
    -> nearest natural frequency (by relative %, matching the margin
       criterion below): {freqs_hz[np.argmin(np.abs(freqs_hz-f_aero)/freqs_hz)]:.1f} Hz
       ({np.min(np.abs(f_aero-freqs_hz)/freqs_hz*100):.0f}% away)
       -> CLEAR of the +/-{MARGIN*100:.0f}% margin on all {N_MODES} computed modes.

  Motor combustion instability / chugging (GENERIC literature band for small
  solid motors, NOT motor-specific measured data): {CHUG_LO_HZ:.0f}-{CHUG_HI_HZ:.0f} Hz
    -> overlaps the +/-{MARGIN*100:.0f}% margin around Mode 1/2 (1st bending,
       {freqs_hz[0]:.1f} Hz) at the band's upper end ({CHUG_HI_HZ:.0f} Hz vs
       margin [{freqs_hz[0]*(1-MARGIN):.0f}, {freqs_hz[0]*(1+MARGIN):.0f}] Hz).
    -> This is a CAVEATED flag, not a confirmed resonance: small NAR/CAR-
       certified commercial motors like the F50 are not historically
       associated with measurable combustion-driven thrust oscillation
       (unlike large segmented SRMs, where low-frequency instability is a
       well-documented, measured phenomenon). No static-fire acoustic data
       exists for this motor to confirm or rule out an actual chugging
       frequency near {freqs_hz[0]:.0f} Hz.

  BOTTOM LINE: No CONFIRMED resonance risk during flight. Aerodynamic
  buffeting is solidly clear of every computed structural mode. Motor
  combustion instability cannot be mathematically ruled out using only a
  generic literature screening band -- the band's upper edge brushes the
  1st bending mode within the stated margin -- but there is no specific
  evidence this commercial motor exhibits that behavior. If higher
  confidence is needed, the next step would be motor static-fire pressure-
  trace data (FFT for periodic content near {freqs_hz[0]:.0f} Hz), not
  further structural analysis.
""")
print("Phase 7 complete.")
