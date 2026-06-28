"""
Phase 1 validation script: single H8 element under uniaxial tension.

Runs the analytical comparison and saves figures to results/.
Run with:  python validate_phase1.py
"""

import os
import sys
import numpy as np

# Use non-interactive Agg backend -- never call plt.show() (blocks on Windows)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3d projection)
from mpl_toolkits.mplot3d.art3d import Line3DCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.element_h8 import (
    stiffness_matrix, stress_at_point, ELEMENT_EDGES, shape_functions, jacobian
)
from src.material import isotropic_D
from src.solver import apply_bcs, solve_linear

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Geometry and material
# ---------------------------------------------------------------------------

CUBE_COORDS = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=float)

E, NU   = 210e9, 0.3      # steel: Young's modulus (Pa), Poisson's ratio
F_TOTAL = 1e6             # applied z-force (N) -- large to get readable displacements

D   = isotropic_D(E, NU)
K_e = stiffness_matrix(CUBE_COORDS, D)

# ---------------------------------------------------------------------------
# Build and solve uniaxial tension system
# BCs kinematically consistent with exact solution (see test file for derivation)
# ---------------------------------------------------------------------------

f = np.zeros(24)
for node in [4, 5, 6, 7]:
    f[node * 3 + 2] = F_TOTAL / 4.0

constrained = [
    0*3+0, 0*3+1, 0*3+2,
    1*3+1, 1*3+2,
    2*3+2,
    3*3+0, 3*3+2,
]
K_mod, f_mod = apply_bcs(K_e, f, constrained)
u = solve_linear(K_mod, f_mod)

# ---------------------------------------------------------------------------
# Analytical solution
# ---------------------------------------------------------------------------

A             = 1.0                        # cross-section area (unit cube, m^2)
L             = 1.0                        # length (unit cube, m)
eps_zz_anal   = F_TOTAL / (E * A)          # axial strain = F/(EA)
uz_top_anal   = eps_zz_anal * L            # top-face displacement = eps * L
eps_xx_anal   = -NU * eps_zz_anal          # Poisson contraction
szz_anal      = F_TOTAL / A               # axial stress = F/A

# FEA values
uz_top_fea    = np.mean([u[n*3+2] for n in [4, 5, 6, 7]])
ux_x1_fea     = np.mean([u[5*3+0], u[6*3+0]])   # x=1 top nodes
sigma         = stress_at_point(0.0, 0.0, 0.0, CUBE_COORDS, D, u)
szz_fea       = sigma[2]
sxx_fea       = sigma[0]
syy_fea       = sigma[1]

# ---------------------------------------------------------------------------
# Print results table
# ---------------------------------------------------------------------------

PASS = "PASS"
FAIL = "FAIL"

def check(fea, anal, rtol=1e-8):
    return PASS if abs(fea - anal) <= rtol * abs(anal) + 1e-20 else FAIL

rows = [
    ("uz top face (m)",      uz_top_fea,   uz_top_anal,   check(uz_top_fea, uz_top_anal)),
    ("ux at x=1 top (m)",    ux_x1_fea,    eps_xx_anal,   check(ux_x1_fea,  eps_xx_anal)),
    ("sigma_zz (Pa)",        szz_fea,      szz_anal,      check(szz_fea,    szz_anal)),
    ("sigma_xx (Pa)",        sxx_fea,      0.0,           PASS if abs(sxx_fea) < 1.0 else FAIL),
    ("sigma_yy (Pa)",        syy_fea,      0.0,           PASS if abs(syy_fea) < 1.0 else FAIL),
]

print("\n" + "="*65)
print("  Phase 1 Validation: Single H8 Element, Uniaxial Tension")
print("="*65)
print(f"  Material: E = {E:.3e} Pa,  nu = {NU},  F_total = {F_TOTAL:.3e} N")
print(f"  Geometry: unit cube [0,1]^3  (L = A = 1 m, 1 m^2)")
print("-"*65)
print(f"  {'Quantity':<28} {'FEA':>14} {'Analytical':>14} {'':>5}")
print("-"*65)
for name, fea, anal, status in rows:
    print(f"  {name:<28} {fea:>14.6e} {anal:>14.6e} {status:>5}")
print("="*65)

all_pass = all(r[3] == PASS for r in rows)
print(f"\n  Overall: {'ALL PASS' if all_pass else 'FAILURES DETECTED'}\n")

# ---------------------------------------------------------------------------
# Figure 1: Element geometry (undeformed unit cube, labelled nodes)
# ---------------------------------------------------------------------------

fig = plt.figure(figsize=(7, 6))
ax  = fig.add_subplot(111, projection="3d")

# Draw edges
for i, j in ELEMENT_EDGES:
    xs = [CUBE_COORDS[i, 0], CUBE_COORDS[j, 0]]
    ys = [CUBE_COORDS[i, 1], CUBE_COORDS[j, 1]]
    zs = [CUBE_COORDS[i, 2], CUBE_COORDS[j, 2]]
    ax.plot(xs, ys, zs, "b-", lw=1.5)

# Draw and label nodes
ax.scatter(*CUBE_COORDS.T, s=60, c="navy", zorder=5)
for i, (x, y, z) in enumerate(CUBE_COORDS):
    ax.text(x, y, z + 0.05, f" {i}", fontsize=8, color="navy")

ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
ax.set_title("H8 Element Geometry\n(unit cube, node labels)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase1_element_geometry.png"), dpi=150)
plt.close("all")
print("  Saved: results/phase1_element_geometry.png")

# ---------------------------------------------------------------------------
# Figure 2: Deformed vs. undeformed (exaggerated scale)
# ---------------------------------------------------------------------------

# Reshape displacements to (8,3)
u_nodes = u.reshape(8, 3)

# Choose a scale factor so the deformation is clearly visible in the plot
max_disp = np.abs(u_nodes).max()
scale    = 0.3 / max_disp   # deformation will be 30% of the element size

coords_def = CUBE_COORDS + scale * u_nodes

fig = plt.figure(figsize=(8, 6))
ax  = fig.add_subplot(111, projection="3d")

# Undeformed (grey dashed)
for i, j in ELEMENT_EDGES:
    xs = [CUBE_COORDS[i, 0], CUBE_COORDS[j, 0]]
    ys = [CUBE_COORDS[i, 1], CUBE_COORDS[j, 1]]
    zs = [CUBE_COORDS[i, 2], CUBE_COORDS[j, 2]]
    ax.plot(xs, ys, zs, color="grey", lw=1, ls="--", alpha=0.6)

# Deformed (coloured by uz)
uz_vals = u_nodes[:, 2]
vmin, vmax = uz_vals.min(), uz_vals.max()
cmap = plt.cm.coolwarm

for i, j in ELEMENT_EDGES:
    uz_mid = 0.5 * (uz_vals[i] + uz_vals[j])
    colour = cmap((uz_mid - vmin) / (vmax - vmin + 1e-30))
    xs = [coords_def[i, 0], coords_def[j, 0]]
    ys = [coords_def[i, 1], coords_def[j, 1]]
    zs = [coords_def[i, 2], coords_def[j, 2]]
    ax.plot(xs, ys, zs, color=colour, lw=2.5)

ax.scatter(*coords_def.T, s=60, c=uz_vals, cmap="coolwarm",
           vmin=vmin, vmax=vmax, zorder=5)

# Colourbar via a dummy scatter on the axis
sm = plt.cm.ScalarMappable(cmap="coolwarm",
                           norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
fig.colorbar(sm, ax=ax, shrink=0.6, label="uz displacement (m)")

ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
ax.set_title(
    f"H8 Element: Deformed Shape (scale x{scale:.0f})\n"
    f"Grey dashed = undeformed,  colour = uz"
)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase1_deformed.png"), dpi=150)
plt.close("all")
print("  Saved: results/phase1_deformed.png")

# ---------------------------------------------------------------------------
# Figure 3: Validation bar chart (FEA vs analytical, relative error)
# ---------------------------------------------------------------------------

labels   = ["uz top", "ux (Poisson)", "sigma_zz"]
fea_vals = [uz_top_fea, ux_x1_fea, szz_fea]
ana_vals = [uz_top_anal, eps_xx_anal, szz_anal]
rel_errs = [abs(f - a) / abs(a) for f, a in zip(fea_vals, ana_vals)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Left: absolute values
x  = np.arange(len(labels))
w  = 0.35
ax = axes[0]
ax.bar(x - w/2, ana_vals, w, label="Analytical", color="steelblue")
ax.bar(x + w/2, fea_vals, w, label="FEA",        color="tomato", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Value (m or Pa)")
ax.set_title("Phase 1: FEA vs Analytical")
ax.legend(); ax.grid(axis="y", alpha=0.3)

# Right: relative error (log scale)
ax2 = axes[1]
ax2.bar(x, rel_errs, color="darkorange")
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=9)
ax2.set_ylabel("Relative error")
ax2.set_yscale("log")
ax2.set_title("Relative Error (log scale)")
ax2.axhline(1e-10, ls="--", color="grey", lw=1, label="1e-10")
ax2.legend(); ax2.grid(axis="y", alpha=0.3)

plt.suptitle(
    f"H8 Single-Element Uniaxial Tension  |  E={E:.2e} Pa, nu={NU}, F={F_TOTAL:.2e} N",
    fontsize=10
)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "phase1_validation.png"), dpi=150)
plt.close("all")
print("  Saved: results/phase1_validation.png\n")
