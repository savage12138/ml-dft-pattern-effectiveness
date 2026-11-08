# Project context

This ECE 8803 study ranks candidate DFT test patterns before exhaustive fault
simulation. Read README.md and data/README.md for the scope and current status.
The current implementation is a BENCH loader and fault-free Boolean simulator.
c17 agrees with handwritten output equations for all 32 input patterns. c432 has
structural checks only. Single stuck-at simulation and ML experiments remain open.

## Environment and checks

- Use Python 3.12 and the repository's .venv; do not assume any macOS host paths.
- On a fresh checkout with Python 3.12 available, run `bash scripts/setup_environment.sh`.
  If necessary, set DFT_PYTHON to a Python 3.12 executable. The script installs only
  into .venv and registers a kernel inside that environment.
- Use `.venv/bin/python -m pytest -q` for correctness tests.
- Use `.venv/bin/ruff check src scripts tests notebooks` for lint checks.
- Use `.venv/bin/python scripts/validate_c17.py` to regenerate the full c17
  comparison in results/c17_validation.json.
- Execute notebooks using this environment and save their outputs. The first
  walkthrough is notebooks/01_circuit_simulation.ipynb.
- Run meaningful checks after changes to parsing, Boolean logic, or fault semantics.
  Report what was actually verified and what remains unverified.

## Scientific constraints

- Preserve the original bytes of data/raw/*.bench and their recorded checksums.
- Preserve primary-input and primary-output declaration order.
- Do not derive candidate features from candidate fault-simulation results.
- Retain every candidate and its complete detected-fault set when labeling;
  cross-pattern fault dropping would make per-pattern labels order-dependent.
- Define the fault universe, fanout-branch handling, and collapsing policy before
  implementing fault labels. Do not assume that gate count equals fault count.
- Use independent reference patterns for empirical rare-fault definitions.
- Keep c499 and c1355 grouped during validation; reserve c1908 for final evaluation.
- Distinguish structural checks, fault-free reference checks, and independent
  fault-simulator validation. The present c17 check does not validate fault labels.
- Keep large regenerable data and .venv out of Git. Commit scripts, configuration,
  source provenance, notebooks with relevant outputs, and small result summaries.
- Do not assume or claim that ML improves coverage or runtime before measuring it.
