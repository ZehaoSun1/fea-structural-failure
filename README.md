# 3D Finite Element Structural Analysis of a Model Rocket Airframe

A 3D finite element solver built from first principles to determine whether a
model rocket's physical airframe survives real flight loads. Fourth project in
a four-part arc: rocket-sim → kalman-sensor-fusion → gnc-closed-loop → this.

*See PROJECT_SPEC.md for the full problem statement and phase breakdown.*

## Setup

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Running tests

```bash
pytest tests/ -v
```

## Running phase validation scripts

```bash
python validate_phase1.py
```

Results (plots, reports) are written to `results/`.

## Status

- [x] Phase 1: Single H8 element — shape functions, B-matrix, K_e, uniaxial validation
- [ ] Phase 2: Multi-element assembly, cantilever benchmark
- [ ] Phase 3: Rocket airframe geometry and meshing
- [ ] Phase 4: Static analysis under flight loads
- [ ] Phase 5: Failure analysis (yield + buckling)
- [ ] Phase 6: Load uncertainty / Monte Carlo safety factors
- [ ] Phase 7: Modal analysis (stretch goal)
- [ ] Phase 8: Polish and documentation
