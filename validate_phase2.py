"""
Phase 2 validation: cantilever beam benchmark against Euler-Bernoulli theory.

Geometry:
  Beam along x-axis, x in [0, L], cross-section y in [0, b], z in [0, h].
  Fixed (clamped) at x = 0.  Tip load P in -z direction at x = L.

Euler-Bernoulli tip deflection:
  delta = P * L^3 / (3 * E * I),   I = b * h^3 / 12

Shear locking:
  H8 with full 2×2×2 Gauss integration cannot reproduce the linear bending
  stress distribution through the element thickness using only trilinear shape
  functions.  The polynomial modes that "want" to bend the element instead
  produce parasitic shear strains that are penalised by the shear modulus,
  making the element artificially stiff.  This effect (shear locking) means:
    - FEA deflection < analytical (too stiff)
    - Error is worst for coarse meshes and high element aspect ratio
    - Refinement (more elements, especially through depth) reduces locking

Run with:  python validate_phase2.py
"""

import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.assembly import build_hex_mesh, assemble_global_K
from src.material import isotropic_D
from src.solver import apply_bcs_sparse, solve_sparse

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Beam parameters
# ---------------------------------------------------------------------------

L  = 1.0     # beam length along x (m)
b  = 0.1     # cross-section width along y (m)
h  = 0.1     # cross-section height along z -- bending direction (m)
P  = 10000.0 # tip load in -z direction (N)
E  = 210e9   # Young's modulus, steel (Pa)
NU = 0.3     # Poisson's ratio
D  = isotropic_D(E, NU)

# Euler-Bernoulli: I = b*h^3/12 (second moment about y-axis)
I_yy     = b * h**3 / 12
delta_EB = P * L**3 / (3 * E * I_yy)


def run_cantilever(nx, ny, nz, use_q6=False):
    """
    Build and solve the cantilever mesh (nx x ny x nz elements).
    Returns (mean uz at tip nodes, n_dof).
    use_q6=True: Wilson/Taylor incompatible-modes element (locking-free).
    use_q6=False: standard H8 full-integration (shear locking).
    """
    nodes, elements = build_hex_mesh(nx, ny, nz, L, b, h)
    n_dof = 3 * nodes.shape[0]

    K = assemble_global_K(nodes, elements, D, use_q6=use_q6)
    f = np.zeros(n_dof)

    # Tip nodes at x = L: distribute load equally
    tip_ids = np.where(np.abs(nodes[:, 0] - L) < 1e-14 + 1e-12*L)[0]
    for nid in tip_ids:
        f[3*nid + 2] = -P / len(tip_ids)

    # Root nodes at x = 0: all DOFs fixed (clamped BC)
    root_ids = np.where(np.abs(nodes[:, 0]) < 1e-14)[0]
    fixed_dofs = []
    for nid in root_ids:
        fixed_dofs += [3*nid, 3*nid+1, 3*nid+2]

    K_mod, f_mod = apply_bcs_sparse(K, f, fixed_dofs)
    u = solve_sparse(K_mod, f_mod)

    uz_tip = float(np.mean(u[3*tip_ids + 2]))
    return uz_tip, n_dof


# ---------------------------------------------------------------------------
# Convergence study: two separate refinement series
#
# Series A: nz=1 (1 element through depth) -- worst shear locking
# Series B: nz=2 (2 elements through depth) -- less locking
#
# Each series refines only along the beam axis (nx), giving a monotone
# convergence path.  Comparing the two series shows how depth-refinement
# reduces locking.  Mixing the series (e.g. going from 8x1x1 to 4x2x2)
# is deliberately NOT done in the convergence table because increasing nz
# while decreasing nx can worsen accuracy.
# ---------------------------------------------------------------------------

series_A = [(2, 1, 1), (4, 1, 1), (8, 1, 1), (16, 1, 1)]
series_B = [(4, 1, 2), (8, 1, 2), (16, 1, 2), (32, 1, 2)]

print("\n" + "="*75)
print("  Phase 2 Validation: Cantilever Beam  (H8 solid elements)")
print("="*75)
print(f"  Beam:     L = {L} m,  b = {b} m,  h = {h} m  (L/h = {L/h:.0f})")
print(f"  Material: E = {E:.3e} Pa,  nu = {NU}")
print(f"  Load:     P = {P:.3e} N (tip, -z direction)")
print(f"  Euler-Bernoulli tip deflection: {delta_EB*1e3:.4f} mm  ({delta_EB:.6e} m)")

def run_series(meshes, series_name, use_q6=False):
    print()
    print(f"  Series {series_name}:")
    print(f"  {'Mesh':<10} {'n_dof':>7}  {'FEA tip (mm)':>14}  {'EB (mm)':>10}  {'% error':>9}")
    print(f"  {'-'*58}")
    results = []
    for nx, ny, nz in meshes:
        uz_tip, n_dof = run_cantilever(nx, ny, nz, use_q6=use_q6)
        fea_mm  = abs(uz_tip) * 1e3
        eb_mm   = delta_EB * 1e3
        pct_err = (eb_mm - fea_mm) / eb_mm * 100
        label   = f"{nx}x{ny}x{nz}"
        print(f"  {label:<10} {n_dof:>7}  {fea_mm:>14.4f}  {eb_mm:>10.4f}  {pct_err:>8.2f}%")
        results.append((label, nx, ny, nz, n_dof, fea_mm, pct_err))
    errors = [r[6] for r in results]
    converging = all(errors[i+1] < errors[i] for i in range(len(errors)-1))
    print(f"  Convergence (monotone decreasing error)? {'YES' if converging else 'NO'}")
    return results

print("-"*75)
print("  --- Standard H8 (full 2x2x2 integration, shear locking present) ---")
res_A = run_series(series_A, "A-H8  (nz=1, severe locking)", use_q6=False)
print("-"*75)
res_B = run_series(series_B, "B-H8  (nz=2, reduced locking)", use_q6=False)
print("-"*75)
print("  --- Q6 Wilson/Taylor incompatible modes (locking-free) ---")
res_A_q6 = run_series(series_A, "A-Q6  (nz=1, Q6 element)", use_q6=True)
print("-"*75)
res_B_q6 = run_series(series_B, "B-Q6  (nz=2, Q6 element)", use_q6=True)
print("="*75)

# How much of the last digit to believe: refine further, and compare with
# Timoshenko beam theory, which adds the shear that Euler-Bernoulli ignores.
G_MOD    = E / (2 * (1 + NU))
delta_T  = delta_EB + P * L / (5/6 * G_MOD * b * h)
print(f"  --- Q6 on finer meshes. Timoshenko tip: {delta_T*1e3:.4f} mm "
      f"({(delta_T/delta_EB - 1)*100:+.2f}% vs Euler-Bernoulli) ---")
for mesh in [(32, 1, 2), (64, 1, 2), (128, 1, 2), (32, 2, 4), (64, 2, 4), (64, 4, 8)]:
    tip = abs(run_cantilever(*mesh, use_q6=True)[0])
    print(f"  {'x'.join(map(str, mesh)):<10} {tip*1e3:>10.4f} mm   {(tip/delta_EB - 1)*100:+6.2f}% vs EB   "
          f"{(tip/delta_T - 1)*100:+6.2f}% vs Timoshenko")
print("="*75)
results = res_A + res_B

# H8 vs Q6 comparison at key mesh (Series B finest)
h8_finest = res_B[-1][5]   # mm, 32x1x2 H8
q6_finest = res_B_q6[-1][5]  # mm, 32x1x2 Q6
eb_mm_val = delta_EB * 1e3
print()
print(f"  H8 vs Q6 at finest mesh (32x1x2):  H8 = {h8_finest:.4f} mm ({(eb_mm_val-h8_finest)/eb_mm_val*100:.2f}% error)")
print(f"                                      Q6 = {q6_finest:.4f} mm ({(eb_mm_val-q6_finest)/eb_mm_val*100:.2f}% error)")
print(f"  Improvement factor: {(eb_mm_val-h8_finest)/(eb_mm_val-q6_finest):.1f}x reduction in error")
print("="*75)
print()

# ---------------------------------------------------------------------------
# Figure 1: Convergence plot -- two series (A: nz=1, B: nz=2)
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))
for res, color, marker, slabel in [
    (res_A, "steelblue", "o", "Series A: nz=1 (severe locking)"),
    (res_B, "tomato",    "s", "Series B: nz=2 (reduced locking)"),
]:
    nd_s  = [r[4] for r in res]
    err_s = [r[6] for r in res]
    lbl_s = [r[0] for r in res]
    ax.plot(nd_s, err_s, f"{marker}-", color=color, lw=2, markersize=8, label=slabel)
    for nd, err, lbl in zip(nd_s, err_s, lbl_s):
        ax.annotate(lbl, (nd, err), textcoords="offset points", xytext=(5, 4), fontsize=7)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of DOFs (log scale)")
ax.set_ylabel("Tip deflection error vs. Euler-Bernoulli (%)")
ax.set_title(
    f"Cantilever Beam Convergence -- H8 Full-Integration (shear locking)\n"
    f"L={L}m, b x h={b} x {h}m, E={E:.2e}Pa, P={P:.0f}N"
)
ax.grid(True, which="both", alpha=0.3)
ax.axhline(5.0, color="grey", ls="--", lw=1, label="5% threshold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase2_convergence.png"), dpi=150)
plt.close("all")
print("  Saved: results/phase2_convergence.png")

# ---------------------------------------------------------------------------
# Figure 2: Deformed beam shape -- finest mesh from Series B (32x1x2)
# ---------------------------------------------------------------------------

nx_fine, ny_fine, nz_fine = 32, 1, 2
nodes_f, elements_f = build_hex_mesh(nx_fine, ny_fine, nz_fine, L, b, h)
n_dof_f = 3 * nodes_f.shape[0]

K_f = assemble_global_K(nodes_f, elements_f, D)
f_f = np.zeros(n_dof_f)

tip_ids_f  = np.where(np.abs(nodes_f[:, 0] - L) < 1e-14 + 1e-12*L)[0]
root_ids_f = np.where(np.abs(nodes_f[:, 0]) < 1e-14)[0]

for nid in tip_ids_f:
    f_f[3*nid + 2] = -P / len(tip_ids_f)

fixed_f = []
for nid in root_ids_f:
    fixed_f += [3*nid, 3*nid+1, 3*nid+2]

K_mod_f, f_mod_f = apply_bcs_sparse(K_f, f_f, fixed_f)
u_f = solve_sparse(K_mod_f, f_mod_f)

# Centerline: y = 0 (bottom of cross-section, ny=1 so only one y-layer), z = h/2
mid_z_mask = np.abs(nodes_f[:, 2] - h/2) < 1e-12 + 1e-10
y0_mask    = np.abs(nodes_f[:, 1]) < 1e-14
cl_mask    = mid_z_mask & y0_mask
centerline_ids = np.where(cl_mask)[0]
sort_idx       = np.argsort(nodes_f[centerline_ids, 0])
cl_ids         = centerline_ids[sort_idx]

x_undef    = nodes_f[cl_ids, 0]
z_undef    = nodes_f[cl_ids, 2]
uz_cl      = u_f[3*cl_ids + 2]
z_deformed = z_undef + uz_cl
fea_tip_mm = abs(uz_cl[-1]) * 1e3
pct_err_fine = (delta_EB - abs(uz_cl[-1])) / delta_EB * 100

# Analytical EB deflection: delta(x) = P*x^2*(3L-x)/(6EI)
x_anal = np.linspace(0, L, 200)
z_anal = -P * x_anal**2 * (3*L - x_anal) / (6 * E * I_yy) + h/2

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(x_undef, z_undef,    "k--", lw=1.5, label="Undeformed centerline")
ax.plot(x_undef, z_deformed, "b-o", lw=2,   markersize=4,
        label=f"FEA (32x1x2): tip = {fea_tip_mm:.3f} mm")
ax.plot(x_anal,  z_anal,     "r--", lw=1.5,
        label=f"Euler-Bernoulli: tip = {delta_EB*1e3:.3f} mm")
ax.set_xlabel("x (m)")
ax.set_ylabel("z (m)")
ax.set_title(
    f"Cantilever Beam Deformed Shape (32x1x2 mesh)\n"
    f"Error = {pct_err_fine:.2f}% (FEA too stiff -- shear locking)"
)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase2_deformed_beam.png"), dpi=150)
plt.close("all")
print("  Saved: results/phase2_deformed_beam.png")

# ---------------------------------------------------------------------------
# Figure 3: Bar chart -- Series B meshes, FEA vs EB
# ---------------------------------------------------------------------------

mesh_labels = [r[0] for r in res_B]
fea_vals    = [r[5] for r in res_B]
err_vals    = [r[6] for r in res_B]
eb_val      = delta_EB * 1e3

x = np.arange(len(mesh_labels))
w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

ax = axes[0]
ax.bar(x - w/2, [eb_val]*len(x), w, label="Euler-Bernoulli", color="steelblue")
ax.bar(x + w/2, fea_vals,        w, label="FEA (H8)",        color="tomato", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(mesh_labels, rotation=10, fontsize=9)
ax.set_ylabel("Tip deflection (mm)")
ax.set_title("FEA vs. Euler-Bernoulli (Series B: nz=2)")
ax.legend(); ax.grid(axis="y", alpha=0.3)

ax2 = axes[1]
ax2.bar(x, err_vals, color="darkorange")
ax2.set_xticks(x); ax2.set_xticklabels(mesh_labels, rotation=10, fontsize=9)
ax2.set_ylabel("Error vs. EB (%)")
ax2.set_title("Shear-locking error by mesh\n(positive = FEA too stiff)")
ax2.axhline(5.0, ls="--", color="grey", lw=1, label="5% line")
ax2.legend(); ax2.grid(axis="y", alpha=0.3)

plt.suptitle(
    f"Phase 2: Cantilever Beam Benchmark  |  E={E:.2e}Pa, nu={NU}, P={P:.0f}N, L={L}m",
    fontsize=10
)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase2_mesh_comparison.png"), dpi=150)
plt.close("all")
print("  Saved: results/phase2_mesh_comparison.png")
print()
