"""
Checks on the free-flight results (Dec 2026).

  1. Bending. Fit axial stress = a + b x over one ring of elements and turn the
     slope into a bending moment (b * I). Compare it with beam theory for the
     bolted tube, F (L - z), and for the free tube, F z (1 - z/L)^2.
  2. Skin stress. The solver reports stress at element centers, inside the wall.
     The beam formula M R_o / I + N / A gives the value at the outer skin.
  3. Frequency. First bending mode of the bolted and free tube against a
     Timoshenko beam model, then with an assumed 0.3 kg on the ends. Loose end
     weights also create ovalling modes, so bending is picked by its shape.
  4. Buckling. A free uniform column pushed at one end by a thrust that turns
     with it, the problem in Beal, AIAA Journal 3, 486 (1965), against
     pi^2/4 EI/L^2 for a column bolted at one end. Linear and elastic: the
     aluminum would yield long before the free-column load.

Run with:  python free_flight_checks.py
"""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from free_flight_loads import (R_O, T_WALL, L, EXTRA_KG, setup, end_ring, free_flight)
from src.loads import (AL_E, AL_NU, AL_RHO, AL_SY, rocket_sim_peak_loads,
                       base_constrained_dofs, build_load_combined)
from src.modal import solve_modal
from src.postprocess import compute_element_stresses, element_centroids
from src.solver import apply_bcs_sparse, solve_sparse

R_I = R_O - T_WALL
A = np.pi * (R_O**2 - R_I**2)
I = np.pi / 4 * (R_O**4 - R_I**4)


def section_moment(cent, stress, z):
    ring = np.abs(cent[:, 2] - z) < 1e-6
    slope, _ = np.polyfit(cent[ring, 0], stress[ring, 2], 1)
    return abs(slope) * I


def timoshenko_f1(m_bottom=0.0, m_top=0.0, clamped=False, n=200):
    """First bending frequency (Hz) from shear-flexible beam elements."""
    G, m = AL_E / (2 * (1 + AL_NU)), R_I / R_O
    k = 6 * (1 + AL_NU) * (1 + m**2)**2 / ((7 + 6 * AL_NU) * (1 + m**2)**2 + (20 + 12 * AL_NU) * m**2)
    h, N = L / n, 2 * (n + 1)
    p = 12 * AL_E * I / (k * G * A * h**2)
    ke = AL_E * I / ((1 + p) * h**3) * np.array([
        [12, 6*h, -12, 6*h], [6*h, (4 + p)*h*h, -6*h, (2 - p)*h*h],
        [-12, -6*h, 12, -6*h], [6*h, (2 - p)*h*h, -6*h, (4 + p)*h*h]])
    K, M = np.zeros((N, N)), np.zeros((N, N))
    for e in range(n):
        K[2*e:2*e+4, 2*e:2*e+4] += ke
        for q in (2*e, 2*e + 2):
            M[q, q] += AL_RHO * A * h / 2
            M[q+1, q+1] += AL_RHO * I * h / 2
    M[0, 0] += m_bottom
    M[-2, -2] += m_top
    if clamped:
        return np.sqrt(sl.eigh(K[2:, 2:], M[2:, 2:], eigvals_only=True)[0]) / (2 * np.pi)
    return np.sqrt(sl.eigh(K, M, eigvals_only=True)[2]) / (2 * np.pi)


def bending_mode(nodes, K, M, m_bottom, m_top):
    """Lowest elastic mode in which whole rings move sideways together."""
    add = np.zeros(3 * len(nodes))
    for z, m in ((0.0, m_bottom), (L, m_top)):
        ring = end_ring(nodes, z)
        for a in range(3):
            add[3 * ring + a] += m / len(ring)
    w, v = eigsh(K.tocsc(), k=12, M=(M + sp.diags(add)).tocsc(), sigma=-(2 * np.pi * 50)**2, which="LM")
    rings = [np.abs(nodes[:, 2] - z) < 1e-6 for z in np.unique(nodes[:, 2].round(6))]
    for i in np.argsort(w)[6:]:
        u = v[:, i].reshape(-1, 3)
        sideways = sum(r.sum() * (u[r, :2].mean(0)**2).sum() for r in rings)
        if sideways > 0.5 * (u**2).sum():
            return np.sqrt(w[i]) / (2 * np.pi)


def free_column_buckling(n=40):
    """Smallest P L^2 / EI at which a free column under end thrust goes unstable."""
    h, N = 1.0 / n, 2 * (n + 1)
    K, M, G = (np.zeros((N, N)) for _ in range(3))
    x, wt = np.polynomial.legendre.leggauss(4)
    for e in range(n):
        d = slice(2 * e, 2 * e + 4)
        for s, w in zip((x + 1) / 2, wt / 2):
            Nw = np.array([1 - 3*s**2 + 2*s**3, h*(s - 2*s**2 + s**3), 3*s**2 - 2*s**3, h*(s**3 - s**2)])
            B = np.array([(6*s**2 - 6*s)/h, 1 - 4*s + 3*s**2, (6*s - 6*s**2)/h, 3*s**2 - 2*s])
            C = np.array([(12*s - 6)/h**2, (6*s - 4)/h, (6 - 12*s)/h**2, (6*s - 2)/h])
            K[d, d] += w * h * np.outer(C, C)
            M[d, d] += w * h * np.outer(Nw, Nw)
            G[d, d] += w * h * (1 - (e + s) * h) * np.outer(B, B)   # compression falls to zero at the top
    turn = np.zeros((N, N))
    turn[0, 1] = 1.0                                                # thrust follows the tube
    for P in np.arange(100.0, 120.0, 0.25):
        lam = sl.eigvals(K - P * G - P * turn, M)
        lam = lam[np.argsort(lam.real)][2:5]                        # skip the two rigid motions
        if np.abs(lam.imag).max() > 1.0:
            return P


def main():
    nodes, elements, D, K, M = setup()
    T, _, F, _, _ = rocket_sim_peak_loads(dt=0.01)
    cent = element_centroids(nodes, elements)

    Km, fm = apply_bcs_sparse(K, build_load_combined(nodes, L, T, F), base_constrained_dofs(nodes))
    bolted = compute_element_stresses(nodes, elements, D, solve_sparse(Km, fm))
    _, free, _ = free_flight(nodes, elements, D, K, M, T, F)
    print("Bending moment (N m)          solver    beam     gap")
    for name, s, z, beam in (("bolted, 13 mm up", bolted, 0.0125, F * (L - 0.0125)),
                             ("in flight, 163 mm up", free, 0.1625, F * 0.1625 * (1 - 0.1625 / L)**2)):
        got = section_moment(cent, s, z)
        print(f"  {name:26s} {got:8.3f} {beam:8.3f} {100 * (got / beam - 1):+6.1f}%")

    s = np.linspace(0, 1, 2001)
    skin_bolted = F * L * R_O / I + T / A
    skin_free = (F * L * s * (1 - s)**2 * R_O / I + T * (1 - s) / A).max()
    print(f"Outer-skin stress, beam theory: bolted {skin_bolted/1e6:.2f} MPa (SF {AL_SY/skin_bolted:.0f}), "
          f"in flight {skin_free/1e6:.2f} MPa (SF {AL_SY/skin_free:.0f})")

    print("First bending (Hz)            solver  Timoshenko    gap")
    f_clamped, _, _ = solve_modal(K.tocsc(), M.tocsc(), base_constrained_dofs(nodes), n_modes=2)
    rows = [("bolted base", f_clamped[0], timoshenko_f1(clamped=True))]
    for name, b, t in (("free, bare", 0, 0), ("free, +0.3 kg at one end", 0, EXTRA_KG),
                       ("free, +0.3 kg split", EXTRA_KG / 2, EXTRA_KG / 2)):
        rows.append((name, bending_mode(nodes, K, M, b, t), timoshenko_f1(b, t)))
    for name, f, ft in rows:
        print(f"  {name:26s} {f:8.1f} {ft:9.1f} {100 * (f / ft - 1):+8.1f}%")

    Pc = free_column_buckling()
    unit = AL_E * I / L**2
    print(f"Column buckling: free {Pc:.1f} EI/L^2, bolted {np.pi**2/4:.2f} EI/L^2, so {Pc/(np.pi**2/4):.0f} times harder. "
          f"In thrusts: {Pc*unit/T:,.0f} and {np.pi**2/4*unit/T:.0f}")


if __name__ == "__main__":
    main()
