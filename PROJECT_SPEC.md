# 3D Finite Element Structural Analysis of a Model Rocket Airframe

## Project Goal
Build a 3D finite element analysis (FEA) solver from first principles --
mesh handling, element stiffness formulation, global system assembly, and
solution -- to determine whether a model rocket's physical airframe survives
the actual flight loads computed in rocket-sim. This is the fourth project
in a four-part arc (rocket-sim -> kalman-sensor-fusion -> gnc-closed-loop ->
this project), completing the thesis that real systems fail not just from
imperfect knowledge, imperfect sensing, or imperfect execution, but from
imperfect MATERIALS: even with a perfect flight plan, perfect state
estimate, and perfect control, the physical structure itself can fail under
real loads. This directly mirrors a real structural failure during a flight
that motivates this entire body of work.

This is meant to be the most substantial and rigorous of the four projects.
Full 3D solid elements, not simplified beam/shell approximations. Expect
real debugging difficulty, similar to or exceeding gnc-closed-loop's Phase
4 -- this is intentional, not a sign something is wrong.

## Context and motivation (for the README and personal narrative)
rocket-sim assumed a perfectly rigid airframe. kalman-sensor-fusion assumed
perfect sensing was the only obstacle. gnc-closed-loop assumed that with
good estimation and control, the vehicle would fly as planned. None of the
three asked: does the PHYSICAL STRUCTURE survive the loads it experiences?
This project answers that question using real computational structural
mechanics: build a 3D finite element solver, validate it rigorously against
known analytical solutions, then apply it to the actual time-varying loads
(thrust, aerodynamic pressure, G-forces) that rocket-sim computes, to
determine where, when, and how the airframe would fail.

## Important working style requirements
- Build this INCREMENTALLY, in the phases listed below. Do NOT proceed to a
  later phase until the current phase is validated against a known
  analytical solution. This matters MORE here than in prior projects,
  because 3D stress/strain results are not intuitively checkable the way
  "does the rocket land near the target" was -- validation against known
  closed-form solutions is the ONLY reliable correctness check available.
- After implementing each phase, STOP and explain in plain language: what
  was implemented, why it matters, what the validation check actually
  proves (and does not prove), and what to look at in the output.
- Write tests for each phase BEFORE moving to the next phase, including at
  minimum one comparison against a textbook analytical solution.
- Use clear variable names and comment the MECHANICS/MATH (e.g., which
  shape function, which stress-strain relation, which element formulation)
  not just the code logic.
- Set up a clean project structure (src/, tests/, results/, README.md)
  early, with a virtual environment and a requirements.txt. Use numpy and
  scipy (sparse linear solvers) as the core dependencies; a basic mesh
  generation library may be used if implementing a fully custom 3D mesher
  is impractical in the available time -- discuss this tradeoff with me
  explicitly before deciding, do not silently pull in a full external FEA
  library that would do the actual element/assembly/solve work for you.
- All plots/figures MUST save to file (plt.savefig + plt.close('all')) and
  must NEVER call plt.show() -- this caused major time loss in a prior
  project from indefinite blocking on Windows.
- Do NOT add "Co-authored-by" trailers to any git commit messages.
- At the end of each validated phase, commit with a clear, descriptive
  message.
- If something is ambiguous, or if a phase is taking a very long time with
  no clear path to validation, STOP and tell me directly rather than
  continuing to iterate indefinitely. Summarize what's been tried, what
  the current best hypothesis is, and propose one minimal next test.

## Phase 1: Single-element validation (the foundation)
- Implement the formulation for a single 3D solid element (e.g., an
  8-node hexahedral "brick" element, or a 4-node tetrahedral element --
  discuss and choose one explicitly, explaining the tradeoff).
- Derive/implement: shape functions, the strain-displacement matrix B,
  the element stiffness matrix K_e = integral(B^T D B dV) using Gauss
  quadrature, where D is the material stiffness (constitutive) matrix from
  Young's modulus and Poisson's ratio.
- Validate on a SINGLE element with a known, simple, hand-checkable
  analytical answer (e.g., a single cube element under uniaxial tension,
  compared against the basic stress = F/A, strain = stress/E relations).
- Explain: what a shape function physically represents, why Gauss
  quadrature is used for the integral, and what the stiffness matrix
  physically means (force-displacement relationship for the element).

## Phase 2: Multi-element assembly and a validated benchmark structure
- Implement global stiffness matrix assembly: combining multiple element
  stiffness matrices into one large (sparse) system based on shared nodes.
- Implement boundary condition application (fixed displacement constraints)
  and the global solve (K * u = F) using a sparse linear solver.
- Validate against a CLASSIC, well-documented analytical benchmark with a
  known closed-form solution -- e.g., a cantilever beam meshed with solid
  elements, compared against Euler-Bernoulli beam theory deflection, or a
  thick-walled cylinder under internal pressure compared against the Lamé
  equations.
- This validation is the single most important checkpoint in the entire
  project: do not proceed past this phase until the FEA result matches the
  analytical solution to a clearly stated, reasonable tolerance, and you
  understand why any remaining discrepancy exists (e.g., mesh coarseness).
- Explain: why assembly works the way it does (shared nodes accumulate
  stiffness contributions from every connected element), what boundary
  conditions physically represent, and how mesh refinement should improve
  accuracy (a basic convergence check: does the answer get closer to the
  analytical solution as the mesh is refined?).

## Phase 3: Rocket airframe geometry and meshing
- Construct a simplified but realistic 3D rocket airframe geometry: a thin-
  walled cylindrical body tube (with realistic wall thickness, material --
  e.g., a specific aluminum or composite layup with real published
  material properties, cited), at minimum; a nose cone and fin geometry if
  time allows.
- Generate or import a 3D mesh of this geometry. Explicitly discuss with me
  whether to hand-build a simple structured mesh for this specific geometry
  (more rigorous, more time) or use a lightweight open-source meshing tool
  to generate node/element data that your OWN solver from Phases 1-2 then
  consumes (the solver must remain self-written; only mesh GENERATION may
  use an external tool if needed).
- Output: a visualization of the mesh itself (3D plot of nodes/elements)
  before any analysis -- confirm the geometry and mesh look correct first.
- Explain: the tradeoffs in mesh density (more elements = more accurate but
  much slower) and what "thin-walled" structural behavior implies for
  expected stress patterns (e.g., hoop stress under internal pressure,
  bending stress under lateral loads).

## Phase 4: Static structural analysis under real flight loads
- Extract realistic load cases from rocket-sim's outputs: peak aerodynamic
  pressure (dynamic pressure q = 0.5 * rho * v^2, applied as distributed
  pressure on the airframe surface), peak axial thrust load (compression
  at the base from the motor), and peak lateral/bending load (from gimbal
  thrust vector or wind-induced angle of attack).
- Apply these as boundary conditions/loads to the meshed rocket structure
  and solve for the resulting 3D stress and strain fields.
- Output: 3D visualization of stress distribution across the airframe
  (e.g., a color-mapped stress plot), clearly showing where stress
  concentrates (expect: near the motor mount, near any geometric
  discontinuity, at the base under axial compression).
- Explain: which load case(s) actually drive the worst-case stress, and
  why -- connect this back to physical intuition (e.g., thin-walled tubes
  under axial compression are often buckling-critical, not just
  stress-critical -- a preview for Phase 5).

## Phase 5: Failure analysis
- Apply real failure criteria: compare computed stresses against the
  material's yield strength (max stress / von Mises stress criterion) AND
  check for buckling instability separately (a thin-walled cylinder under
  axial compression can buckle at a load well below its material yield
  strength -- use the classical Euler/shell buckling formula as a
  cross-check against your FEA-computed critical buckling load if
  feasible, e.g. via a simple eigenvalue buckling analysis or a
  load-scaling sweep to find the critical load).
- Identify: at what load level, and at what specific location on the
  airframe, does the structure first fail (yield) or become unstable
  (buckle) -- whichever occurs first.
- Output: a clear safety factor calculation (ratio of failure load to
  actual expected flight load) for the worst-case load condition.
- Explain: the difference between material failure (yielding/fracture) and
  structural instability (buckling) -- these are different physical
  phenomena with different governing equations, and a structure can be
  "strong enough" by one criterion while failing the other.

## Phase 6: Load uncertainty -- connecting back to the Monte Carlo work
- Using the load VARIABILITY already characterized in rocket-sim's Monte
  Carlo dispersion analysis and gnc-closed-loop's wind sensitivity sweep
  (e.g., variation in peak dynamic pressure, peak G-load, peak bending
  moment across realistic flight variability), propagate this load
  uncertainty into a distribution of safety factors rather than a single
  deterministic answer.
- Output: a distribution (histogram) of computed safety factors across
  many simulated flights, identifying what fraction of realistic flights
  would be expected to structurally fail or buckle, not just the single
  worst-case number from Phase 5.
- Explain: why a single worst-case safety factor calculation, while useful,
  doesn't tell the whole story -- and how this connects directly back to
  the dispersion/robustness analyses in the first two projects.

## Phase 7 (stretch goal, optional): Basic dynamic/modal analysis
- If Phases 1-6 are solid and validated: compute the structure's natural
  vibration frequencies and mode shapes (a generalized eigenvalue problem,
  K*phi = lambda*M*phi, using the same stiffness matrix plus a mass
  matrix).
- Check whether any natural frequency is dangerously close to a known
  excitation frequency during flight (e.g., motor combustion
  instability/chugging frequency, or aerodynamic buffeting) -- this is a
  real, common cause of structural failure (resonance) distinct from
  simple overload.
- This is optional -- only pursue if everything else is solid and validated
  and you have time/energy remaining.

## Phase 8: Polish and documentation
- Clean up all visualizations (clear labels, units, colorbars, legends).
- Write a README.md structured like a technical report: problem statement,
  the validation methodology (this matters enormously here -- be explicit
  about every analytical benchmark used and how closely the FEA matched
  it), methods for each phase, results (the failure analysis and the
  load-uncertainty distribution), limitations, an explicit connection back
  to all three prior projects (and to the real flight failure that
  motivated the whole body of work, if you choose to include that
  connection), and how to run the code.
- Ensure the repo is clean and presentable for a GitHub portfolio link.

## Deliverables I want at the end
1. A working, RIGOROUSLY VALIDATED 3D finite element solver built from
   first principles (not using an external FEA library for the core
   solve)
2. A realistic rocket airframe model analyzed under actual flight loads
   computed by rocket-sim
3. A clear failure analysis identifying the governing failure mode,
   location, and safety factor
4. A load-uncertainty analysis connecting back to the Monte Carlo /
   robustness work in the first two projects
5. A polished README that ties all four projects into one coherent,
   complete narrative arc
6. Deep enough understanding of finite element theory, validation
   methodology, and failure analysis that I can confidently explain every
   phase, including the validation benchmarks and their tolerances, in an
   interview

Start with Phase 1. Discuss element type choice (hex vs. tet) with me
explicitly before implementing, then build and validate the single-element
formulation.
