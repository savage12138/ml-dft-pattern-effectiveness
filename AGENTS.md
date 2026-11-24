# Project context

This ECE 8803 study ranks candidate DFT test patterns before exhaustive fault
simulation. Read README.md and data/README.md for the scope and current status.
The implementation includes a BENCH loader, fault-free simulation, and deductive
single stuck-at stem/branch simulation under docs/fault-model.md. `detect_faults`
is deductive by default; `simulate_fault` and `detect_faults_serial` remain serial
references for inspection and verification. c17 has exhaustive
independent Verilog checks; c432 has sampled checks. The first 1,000-pattern c432
pilot compares random and informed coverage orderings. Feature schema v1 provides
35 label-independent numeric columns; see docs/features.md and notebook 03.
The fixed c432 held-out ranking experiment is complete. See docs/ranking-experiment.md
and executed notebook 04. The nested development-family study is documented in
docs/cross-circuit.md. The independent-reference rare-fault comparison is documented in
docs/rare-faults.md. The final fitted models and five-pool c1908 protocol are frozen
as described in docs/development-freeze.md. The authorized final evaluation is documented in docs/c1908-final.md.

## GitHub and local synchronization

- The user requests that every completed, verified change be committed and pushed
  to GitHub, then synchronized to their local checkout. This is standing
  authorization; do not ask again for routine commits, pushes, or safe pulls.
- Use `https://github.com/savage12138/ml-dft-pattern-effectiveness.git` as the
  shared repository. Fetch first and preserve other work; do not force-push.
- The user's macOS checkout is
  `/Users/yidawang/Documents/ECE8803/ml-dft-pattern-effectiveness`. This is a
  separate machine, not a path to create or substitute inside the cloud workspace.
- When a local execution connection is available, inspect its branch and working
  tree, then fast-forward it to the published changes. Preserve uncommitted work
  and report conflicts or divergence instead of overwriting them.
- Cloud execution alone cannot update that macOS directory. If no local execution
  connection is available, complete the GitHub push, clearly report local sync as
  pending, and provide the exact `git pull --ff-only` command for the local checkout.
- Verify the published commit and local commit separately. Never describe pushing
  to GitHub as proof that the local checkout was updated. Keep regenerable bulk
  datasets, caches, and virtual environments out of Git as described below.

## Teaching style

- Put a plain-language explanatory comment above every non-import Python code
  line, including source, scripts, tests, and notebook code cells. Explain the
  purpose and Python behavior for readers who do not know the language.
- Include continuation lines and closing delimiters. Existing docstrings and
  multiline string contents are explanatory text or data, not executable lines;
  do not insert comments inside them or alter benchmark fixtures.
- Preserve this convention when adding or changing code. Prefer clear variable
  names and short statements over densely packed expressions.
- In displayed circuit equations, use a centered dot (`\cdot`) for AND, a plus
  sign for OR, and an overbar (`\overline{...}`) for inversion. Explain that these
  are Boolean operations rather than ordinary arithmetic when introducing them.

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
- Install the independent reference tool with `bash scripts/setup_iverilog.sh`
  on Linux x86-64, or use a system Icarus Verilog installation (`iverilog`, `vvp`).
- Run `.venv/bin/python scripts/validate_faults.py` after changing simulation or
  reference code. The pilot rejects validation reports with stale source hashes.
- Run `.venv/bin/python scripts/run_pilot.py` to regenerate labels and coverage
  diagnostics, or execute notebooks/02_fault_simulation_and_pilot.ipynb.
- Run `.venv/bin/python scripts/extract_features.py` to regenerate the 1,000-row
  c432 feature CSV and compact summary, or execute notebooks/03_feature_extraction.ipynb.
  This pipeline requires no label files and does not run fault simulation.
- Run `.venv/bin/python scripts/benchmark_fault_simulators.py` for paired serial
  versus deductive timings with full detection-set equality checks. Describe its
  measured workload and environment; do not generalize the speed ratio to ML gains.
- Run `.venv/bin/python scripts/run_ranking_experiment.py` to regenerate c432 ranking
  results from the fixed protocol, then execute notebook 04 to refresh its outputs.
  Verify the original development fingerprints and pre-label test freeze. Pair each
  random timing measurement with seed zero's coverage.
- Run meaningful checks after changes to parsing, Boolean logic, or fault semantics.
  Report what was actually verified and what remains unverified.

## Scientific constraints

- Preserve the original bytes of data/raw/*.bench and their recorded checksums.
- Preserve primary-input and primary-output declaration order.
- Do not derive candidate features from candidate fault-simulation results.
- Select model columns using the explicit FEATURE_NAMES whitelist; candidate IDs
  and raw input strings are metadata. Verify actual IDs and bit strings before
  joining labels. Fit learned transforms only on training data; extraction does
  not fit scalers, selectors, models, or empirical rarity statistics.
- Retain every candidate and its complete detected-fault set when labeling;
  cross-pattern fault dropping would make per-pattern labels order-dependent.
- Define the fault universe, fanout-branch handling, and collapsing policy before
  implementing fault labels. Do not assume that gate count equals fault count.
- Use independent reference patterns for empirical rare-fault definitions.
- Keep c499 and c1355 grouped during validation. Preserve the frozen c1908 evaluation as the final test of the original models.
- Distinguish structural checks, fault-free reference checks, and independent
  fault-simulator validation. c432 checks are sampled, not exhaustive. The informed
  coverage references require complete labels and are not deployable ML rankings.
- Keep large regenerable data and .venv out of Git. Commit scripts, configuration,
  source provenance, notebooks with relevant outputs, and small result summaries.
- Do not assume or claim that ML improves coverage or runtime before measuring it.
