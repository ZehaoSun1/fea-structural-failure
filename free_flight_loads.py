"""
Free-flight load case (Dec 2026).

validate_phase4.py bolts the tube's base and pushes sideways on the top (LC3).
A thrust-vectored rocket is the other way round: nothing holds it, and the
motor pushes sideways on the BOTTOM. This script reruns the same mesh, element,
material and forces that way, using inertia relief:

  1. Apply the thrust and the 15 degree side force at the motor end.
  2. Find the rigid-body acceleration they cause (6 numbers).
  3. Subtract mass x acceleration at every node, so the loads balance exactly.
  4. Hold 3 nodes just enough to stop rigid motion. Because the loads already
     balance, those supports should carry no force. That is the check.

A real rocket also carries a motor, nose and recovery gear, so the case is
repeated with an ASSUMED extra 0.3 kg at the nose, at the tail, or split.
Aerodynamic side loads are not included.

For a bare uniform tube the bending moment is M(z) = F z (1 - z/L)^2, which
peaks at 4/27 F L, a third of the way up. The bolted case peaks at F L.

Run with:  python free_flight_loads.py
"""
import numpy as np
import scipy.sparse as sp

from src.mesh import build_cylinder_mesh
from src.assembly import assemble_global_K, assemble_global_M
from src.material import isotropic_D
from src.loads import (AL_E, AL_NU, AL_RHO, AL_SY, rocket_sim_peak_loads,
                       base_constrained_dofs, build_load_combined)
from src.solver import apply_bcs_sparse, solve_sparse
from src.postprocess import compute_element_stresses, von_mises, element_centroids

R_O, T_WALL, L = 0.027, 0.002, 0.500
N_THETA, N_AXIAL, N_RAD = 36, 20, 1
EXTRA_KG = 0.300


def setup():
    nodes, elements = build_cylinder_mesh(R_O, T_WALL, L, N_THETA, N_AXIAL, N_RAD)
    D = isotropic_D(AL_E, AL_NU)
    K = assemble_global_K(nodes, elements, D, use_q6=True).tocsr()
    M = assemble_global_M(nodes, elements, AL_RHO).tocsr()
    return nodes, elements, D, K, M


def end_ring(nodes, z):
    return np.where(np.abs(nodes[:, 2] - z) < 1e-9)[0]


def rigid_modes(nodes):
    """Six rigid-body motions (3 translations, 3 small rotations), one per column."""
    n = len(nodes)
    R = np.zeros((3 * n, 6))
    x, y, z = nodes.T
    for a in range(3):
        R[a::3, a] = 1.0
    R[1::3, 3], R[2::3, 3] = -z, y      # rotation about x
    R[0::3, 4], R[2::3, 4] = z, -x      # rotation about y
    R[0::3, 5], R[1::3, 5] = -y, x      # rotation about z
    return R


def free_flight(nodes, elements, D, K, M, thrust, side, extra_bottom=0.0, extra_top=0.0):
    n = len(nodes)
    add = np.zeros(3 * n)
    for z, m in ((0.0, extra_bottom), (L, extra_top)):
        ring = end_ring(nodes, z)
        for a in range(3):
            add[3 * ring + a] += m / len(ring)
    Mt = M + sp.diags(add)

    f = np.zeros(3 * n)
    motor = end_ring(nodes, 0.0)
    f[3 * motor + 2] = thrust / len(motor)
    f[3 * motor + 0] = side / len(motor)

    R = rigid_modes(nodes)
    accel = np.linalg.solve(R.T @ (Mt @ R), R.T @ f)
    f_net = f - Mt @ (R @ accel)

    # Six supports on three nodes, statically determinate.
    a = motor[np.argmax(nodes[motor, 0])]
    b = motor[np.argmin(nodes[motor, 0])]
    c = motor[np.argmax(nodes[motor, 1])]
    pins = np.array([3*a, 3*a+1, 3*a+2, 3*b+1, 3*b+2, 3*c+2])
    K_mod, f_mod = apply_bcs_sparse(K, f_net, pins)
    u = solve_sparse(K_mod, f_mod)
    reaction = np.abs((K @ u - f_net)[pins]).max()
    stress = compute_element_stresses(nodes, elements, D, u)
    return u, stress, reaction


def main():
    nodes, elements, D, K, M = setup()
    T, _, F, _, _ = rocket_sim_peak_loads(dt=0.01)
    cz = element_centroids(nodes, elements)[:, 2]

    K_mod, f_mod = apply_bcs_sparse(K, build_load_combined(nodes, L, T, F), base_constrained_dofs(nodes))
    bolted = von_mises(compute_element_stresses(nodes, elements, D, solve_sparse(K_mod, f_mod)))
    print(f"Thrust {T:.1f} N, side force {F:.2f} N, yield {AL_SY/1e6:.0f} MPa")
    print(f"Peak bending moment, beam theory: bolted {F*L:.2f} N m, free bare tube {4/27*F*L:.2f} N m")
    print(f"{'case':34s} {'peak MPa':>9s} {'at z mm':>8s} {'SF':>7s} {'support N':>10s}")
    print(f"{'bolted base (LC3)':34s} {bolted.max()/1e6:9.2f} {cz[bolted.argmax()]*1e3:8.0f} {AL_SY/bolted.max():7.0f}")
    for name, b, t in (("free flight, bare tube", 0, 0),
                       ("free flight, +0.3 kg at nose", 0, EXTRA_KG),
                       ("free flight, +0.3 kg split", EXTRA_KG/2, EXTRA_KG/2),
                       ("free flight, +0.3 kg at tail", EXTRA_KG, 0)):
        _, s, r = free_flight(nodes, elements, D, K, M, T, F, b, t)
        vm = von_mises(s)
        print(f"{name:34s} {vm.max()/1e6:9.2f} {cz[vm.argmax()]*1e3:8.0f} {AL_SY/vm.max():7.0f} {r:10.1e}")


if __name__ == "__main__":
    main()
