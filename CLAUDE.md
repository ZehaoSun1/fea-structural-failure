# Working Rules

1. Build in strict phases as defined in PROJECT_SPEC.md. Do not start a new phase until I've explicitly approved moving on.
2. Every phase must be validated against a known analytical solution before moving on — this is the only real correctness check for FEA work, since stress/strain fields aren't visually checkable.
3. Write tests for each phase BEFORE moving to the next phase.
4. After implementing each phase, stop and explain in plain language: what was built, why it matters, what the validation actually proves (and doesn't prove), and what to look at in the output.
5. Comment code for the MATH/MECHANICS (which shape function, which stress-strain relation, etc), not just code logic.
6. ALL plots must save to file using plt.savefig() followed by plt.close('all'). NEVER call plt.show() under any circumstances — this blocks indefinitely on Windows when running as a background process with no GUI, and has caused 20-40+ minute false "stuck" waits in a prior project.
7. Do NOT add "Co-authored-by" trailers to any git commit. Configure this now so it never has to be cleaned up later.
8. Suggest a clear, descriptive git commit at the end of every validated phase.
9. Set up clean project structure early: src/, tests/, results/, README.md, a virtual environment, requirements.txt. Core deps: numpy, scipy (sparse solvers). Do not pull in an external FEA library that does the actual element/assembly/solve work — only mesh GENERATION may optionally use a lightweight external tool, and only after discussing the tradeoff with me explicitly.
10. If a phase or debugging investigation is taking a long time with no clear resolution path, STOP. Summarize every hypothesis tried and its result, state the current best theory, and propose ONE minimal next test. Do this proactively, don't wait to be asked.
11. If anything is ambiguous, stop and ask rather than guessing.
