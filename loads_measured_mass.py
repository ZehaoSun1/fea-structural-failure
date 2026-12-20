"""
Measured-mass check on the Phase 4 loads (Dec 2026).

src/loads.py integrates the F50 flight with rocket-sim's 0.5 kg wet / 0.4 kg dry
vehicle. The aluminum tube modeled here weighs about 0.44 kg by itself, so that
vehicle is too light. I weighed the real rocket with its F50 motor installed:
748 g (710 g after the 38 g of propellant burns).

LC1 and LC3 (the governing case) are built from thrust and thrust angle only,
so they do not change with mass. This script reruns the same 1-D flight
integration at the measured mass to show what does change: peak speed and
peak dynamic pressure (LC2), and thrust-to-weight.

Run with:  python loads_measured_mass.py
"""
import numpy as np
import src.loads as L


def run(wet, dry):
    L._MASS_WET, L._MASS_DRY = wet, dry
    L._MDOT = (wet - dry) / L._BURN_TIME
    T, q, F_lat, v, t_q = L.rocket_sim_peak_loads(dt=0.01)   # same step as validate_phase4.py
    return T, q, F_lat, v


if __name__ == "__main__":
    for label, wet, dry in [("rocket-sim vehicle", 0.500, 0.400),
                            ("measured rocket", 0.748, 0.710)]:
        T, q, F_lat, v = run(wet, dry)
        print(f"{label:20s} wet {wet*1000:4.0f} g  peak thrust {T:.1f} N  "
              f"lateral (15 deg) {F_lat:.1f} N  peak speed {v:6.1f} m/s  "
              f"peak q {q/1000:5.2f} kPa  T/W at liftoff {T/(wet*9.81):4.1f}")
