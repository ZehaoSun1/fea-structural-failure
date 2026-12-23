"""
Free-free modal rerun (Dec 2026).

validate_phase7.py clamps the tube's base, the support the cantilever
benchmark uses. A rocket in flight is free at both ends, so this script
solves the same mesh, element and material with every support removed.

Expect six rigid-body modes at (numerically) zero frequency, then the
first bending pair. The free-free Euler-Bernoulli formula is printed
alongside: f1 = (4.730^2 / (2 pi L^2)) * sqrt(E I / (rho A)).

Run with:  python freefree_modal.py
"""
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import eigsh

from src.mesh import build_cylinder_mesh
from src.assembly import assemble_global_K, assemble_global_M
from src.material import isotropic_D
from src.loads import AL_E, AL_NU, AL_RHO, base_constrained_dofs
from src.modal import solve_modal

R_O, T_WALL, L = 0.027, 0.002, 0.500
N_THETA, N_AXIAL, N_RAD = 36, 20, 1

nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, N_THETA, N_AXIAL, N_RAD)
D = isotropic_D(AL_E, AL_NU)
K = assemble_global_K(nodes, elements, D, use_q6=True).tocsc()
M = assemble_global_M(nodes, elements, AL_RHO).tocsc()

f_clamped, _, _ = solve_modal(K, M, base_constrained_dofs(nodes), n_modes=2)

# No supports: K is singular (rigid-body modes), so shift slightly below zero.
sigma = -(2 * np.pi * 50.0) ** 2
w, v = eigsh(K, k=10, M=M, sigma=sigma, which="LM")
order = np.argsort(w)
f_free = np.sqrt(np.clip(w[order], 0.0, None)) / (2 * np.pi)
mode = v[:, order[6]]

# Still points of the first free-free bending mode: average the sideways
# displacement over each ring of nodes, project onto the bending direction,
# and find where it crosses zero along the tube.
z_levels = np.unique(np.round(nodes[:, 2], 9))
ring = np.array([[mode[0::3][np.abs(nodes[:, 2] - z) < 1e-9].mean(),
                  mode[1::3][np.abs(nodes[:, 2] - z) < 1e-9].mean()] for z in z_levels])
lateral = ring @ np.linalg.svd(ring)[2][0]
still = [z_levels[i] - lateral[i] * (z_levels[i + 1] - z_levels[i]) / (lateral[i + 1] - lateral[i])
         for i in range(len(lateral) - 1) if lateral[i] * lateral[i + 1] < 0]

R_I = R_O - T_WALL
A = np.pi * (R_O**2 - R_I**2)
I = np.pi / 4 * (R_O**4 - R_I**4)
c = np.sqrt(AL_E * I / (AL_RHO * A)) / (2 * np.pi * L**2)

print(f"Tube mass (rho*A*L)          : {AL_RHO * A * L * 1000:.1f} g")
print(f"Clamped base, FEA            : {f_clamped[0]:8.1f} Hz")
print(f"Clamped base, beam formula   : {1.875104**2 * c:8.1f} Hz")
print(f"Free-free rigid-body modes   : {np.round(f_free[:6], 3)} Hz")
print(f"Free-free first bending, FEA : {f_free[6]:8.1f} Hz  (pair: {f_free[6]:.1f}, {f_free[7]:.1f})")
print(f"Free-free, beam formula      : {4.730041**2 * c:8.1f} Hz")
# Timoshenko beam (adds shear flexibility and rotary inertia), free at both
# ends. Shear coefficient for a round tube: Cowper (1966).
def timoshenko_free_free(f_guess):
    G = AL_E / (2 * (1 + AL_NU))
    m = R_I / R_O
    k = (6 * (1 + AL_NU) * (1 + m**2)**2
         / ((7 + 6 * AL_NU) * (1 + m**2)**2 + (20 + 12 * AL_NU) * m**2))
    r2, s2 = I / A, AL_E * I / (k * G * A)          # rotary and shear lengths, squared

    def det(f):
        # Deflection w(x) solves  d4w + b2 (r2 + s2) d2w - b2 (1 - b2 r2 s2) w = 0,
        # so w is a mix of cosh ax, sinh ax, cos bx and sin bx.
        b2 = AL_RHO * A * (2 * np.pi * f)**2 / (AL_E * I)
        p, q = b2 * (r2 + s2), b2 * (1 - b2 * r2 * s2)
        a = np.sqrt((-p + np.sqrt(p**2 + 4 * q)) / 2)
        b = np.sqrt((p + np.sqrt(p**2 + 4 * q)) / 2)
        ga, gb = (a**2 + b2 * s2) / a, (b**2 - b2 * s2) / b   # section rotation per unit w
        # Both ends are free: moment (rotation slope) and shear (dw - rotation) vanish.
        rows = []
        for x in (0.0, L):
            ch, sh, co, si = np.cosh(a * x), np.sinh(a * x), np.cos(b * x), np.sin(b * x)
            rows.append([ga * a * ch, ga * a * sh, -gb * b * co, -gb * b * si])
            rows.append([(a - ga) * sh, (a - ga) * ch, (gb - b) * si, (b - gb) * co])
        rows = np.array(rows)
        return np.linalg.det(rows / np.abs(rows).max(axis=0))

    return brentq(det, 0.85 * f_guess, 1.02 * f_guess)


f_timo = timoshenko_free_free(4.730041**2 * c)
print(f"Free-free, Timoshenko beam   : {f_timo:8.1f} Hz  (solver is {100 * (f_free[6] / f_timo - 1):+.1f}%)")
print(f"Free-free still points       : {', '.join(f'{z * 1000:.0f} mm' for z in still)} above the base")
