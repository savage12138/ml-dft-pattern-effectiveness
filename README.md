# ML for DFT Pattern Effectiveness

ECE 8803 project investigating whether inexpensive machine-learning predictions can
prioritize candidate test patterns before exhaustive single stuck-at fault simulation.

[Open the c1908 pattern explorer](https://ml-dft-pattern-effectiveness.pages.dev/).
Explore verified simulation results in your browser. Click a point on the coverage
chart to inspect its pattern, compare the faults detected by two patterns, or
download the selected run as a CSV.

[Try the live c1908 Gradio demo](https://ml-dft-pattern-effectiveness.vercel.app/).
Choose **Simulate selected patterns** with the defaults to reproduce 3,182 distinct
faults, including 358 rare faults, and download the 50-pattern trace as a CSV.

[Read the final project report](docs/final-project-report.md) for the development comparisons, held-out c1908 results, and measured runtime at matched coverage.

The first held-out experiment compares random ordering, ridge regression, random
forest regression, PCA plus ridge, and SPE novelty ranking on c432.

**Status:** deductive single stuck-at simulation and the first c432 labeling/coverage pilot
are implemented. Independent Icarus Verilog checks cover every c17 pattern, a
separate c432 reference sample, and a small all-gates/branch fixture. The original
[fault-free walkthrough](notebooks/01_circuit_simulation.ipynb) and the new
[fault simulation and pilot walkthrough](notebooks/02_fault_simulation_and_pilot.ipynb)
contain executed results. A label-independent feature extractor now generates
35 numeric features for all 1,000 c432 candidates; see the executed
[feature walkthrough](notebooks/03_feature_extraction.ipynb). The completed
[c432 ranking experiment](docs/ranking-experiment.md) evaluates an independent
1,000-pattern test pool. At 50 patterns, random ordering averaged 747.87 distinct
faults and SPE covered 732. SPE reached 98% coverage in 186 patterns versus 724
for timed random seed 0. The [cross-circuit study](docs/cross-circuit.md) evaluates
transfer among four development circuits. The [rare-fault experiment](docs/rare-faults.md)
uses independent reference pools on those same circuits. The [final c1908 evaluation](docs/c1908-final.md) uses five pools on the previously unseen circuit.

Python source, scripts, tests, and notebook cells include explanatory comments
above every non-import code line. Existing docstrings and multiline text/data
are preserved. This teaching convention is also recorded in [AGENTS.md](AGENTS.md).

## Scope

- Development circuits: c432, c499, c880, and c1355; group c499/c1355 in validation.
- Final unseen-circuit evaluation: c1908.
- Simulator validation fixture: c17.
- Features use circuit structure, input statistics, and fault-free logic only.
- Labels retain the full detected-fault set for every candidate pattern.
- Rare faults are defined using an independent reference sample.
- Report unique total/rare-fault coverage versus patterns simulated, plus runtime
  including feature extraction and inference.

The original [project proposal](docs/project-proposal.docx) is preserved in `docs/`.

## Run the c1908 Gradio demo locally

For a first run, follow the [step-by-step local Gradio tutorial](docs/run-gradio-locally.md).
It covers cloning the public repository, installing the demo on macOS, Linux, or
Windows, verifying the 50-pattern result, and reading the downloaded CSV.

Start the app from the repository root using the Python 3.12 environment described below.

```bash
.venv/bin/python app.py
```

Open the local URL printed in the terminal. The demo starts with the rare-fault
classifier, candidate pool **19081001**, and a **50-pattern** budget. In **Explore
patterns**, select a row to see the selected pattern's 33 input pins and the number
of inputs, internal gates, and observable outputs at logic one. Click **Simulate
selected patterns** to draw the cumulative coverage chart. Switch between all and
rare faults. Click a point to inspect the pattern at that rank, or use the chart's
arrow keys and press Enter. Diamonds show the published seed-zero random results
at the measured budgets. Download the CSV below the inspector and import its
`inputs` column as text to preserve leading zeros in the 33-bit vectors.

In **Compare two patterns**, choose any two candidates from the ranked selection
to see which input pins differ. After simulation the comparison shows how many
faults each candidate detects exclusively and how many they share. From rank 2
on the chart, **Compare with previous pattern** opens patterns 859 and 190 for
the default run. They differ at 15 input pins and detect 622 faults only in 859,
449 in both, and 566 only in 190.

The opening run detects **3,182 distinct modeled faults, including 358 rare faults**.
On this same pool and budget, random seed 0 detects 2,712 total and 70 rare, and
input diversity detects 2,994 total and 157 rare. The independent reference defines
857 rare faults among the 3,816 modeled faults.

Choose among five frozen pools, five ranking methods, and the eight published
budgets from 1 to 1,000. **Recorded experiment** shows the measured comparisons for
the selected pool and budget, plus the separate five-pool runtime comparison at
matched coverage. Live runs regenerate candidates from their seed and use the
committed model bundle, netlist, and reference summary. All demo inputs are available
in a fresh checkout. [Final experiment and measurement protocol](docs/c1908-final.md)

The public demo runs on Vercel Hobby. To reproduce the deployment bundle,
run `bash scripts/package_demo.sh vercel` from the repository root. The command
prints the directory containing the container build file, app, and runtime inputs.

## Environment

Use Python **3.12** and a project-local virtual environment. The committed
`requirements-lock.txt` records the resolved environment, including notebook,
demo, and development dependencies. It was generated on macOS with Apple Silicon;
the macOS-only `appnope` dependency has a platform marker. Package imports, tests,
lint, and the notebooks have also been verified in this Linux cloud environment.

For a fresh clone:

```bash
git clone https://github.com/savage12138/ml-dft-pattern-effectiveness.git
cd ml-dft-pattern-effectiveness
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python scripts/check_environment.py
```

Anyone can clone this public repository. Contributors with write access can use
`gh auth login` and `gh auth setup-git` to authenticate for pushes.

For everyday work after the environment has been created:

```bash
source .venv/bin/activate
jupyter lab
```

Launch Jupyter from the repository root so notebooks can use paths relative to it.
Use this environment's Python kernel. In an editor, select `.venv/bin/python`.
The initial local setup also includes a kernel named **Python (ML DFT)**. To
register that name in a fresh environment:

```bash
python -m ipykernel install --sys-prefix --name ml-dft-pattern-effectiveness --display-name 'Python (ML DFT)'
```

To deliberately refresh dependencies:

```bash
python -m pip install --upgrade -e '.[notebook,demo,dev]'
python -m pip freeze --exclude ml-dft-pattern-effectiveness > requirements-lock.txt
python scripts/check_environment.py
```

Review dependency changes before committing a refreshed lock file. Tool installation
is separate from dependency installation; for Homebrew, disable automatic cleanup
when installing project tools (`HOMEBREW_NO_INSTALL_CLEANUP=1`).
Retain the `sys_platform == "darwin"` marker on `appnope` when refreshing the lock.

## Continue in Codex Cloud

Use this same GitHub repository for cloud work. The local .venv is not
copied to the cloud; install a separate environment there from the committed files.
The repository's [AGENTS.md](AGENTS.md) records commands and scientific constraints
for a fresh agent session.

According to the [official cloud environment guide](https://learn.chatgpt.com/docs/environments/cloud-environments),
create an environment through **Work in > Cloud > Create environment** (or
**Settings > Codex Cloud > Environments**), select this repository, and choose
**Get started**. Let Codex prepare the setup, then review the results and publish
the environment. Keep its access set to **Only me**.

Give the setup agent these project-specific instructions:

```text
Use Python 3.12. Read AGENTS.md and README.md. Run bash scripts/setup_environment.sh
from the repository root, then run .venv/bin/python -m pytest -q,
.venv/bin/ruff check src scripts tests notebooks, and
.venv/bin/python scripts/validate_c17.py. Execute notebooks/01_circuit_simulation.ipynb
with the project kernel and confirm 32 patterns with zero mismatches.
Report any Linux dependency incompatibility before changing pinned versions.
Keep the environment private. No API keys or background web services are needed
for this validation milestone.
```

The setup command needs access to Python package registries. The two downloaded
netlists are already in Git, so validation does not need benchmark-site access.
Use the environment's package-manager network preset for installation; add
`sportlab.usc.edu` later if a cloud task needs to acquire the other benchmarks.

After successful setup, select **Publish**, wait for **Environment published**,
then start a cloud task using that environment. Review changes and commit or open
a pull request. Pull merged changes locally before continuing local work.

This repository has now been checked in the attached Linux cloud workspace.
The commands above remain the setup instructions for a fresh environment.
Single-fault validation additionally requires Icarus Verilog as described below.

## Layout

```text
data/raw/                 Small source netlists, with provenance recorded
data/processed/           Regenerable datasets (ignored by Git)
docs/                     Proposal and project documentation
notebooks/                Analysis walkthroughs, with selected outputs saved
results/                  Figures and small result summaries
scripts/                  Reproducible command-line entry points
src/dft_effectiveness/    Reusable Python implementation
tests/                    Simulator and pipeline correctness checks
```

Version code, notebooks, configuration, source provenance, and selected results.
Keep the virtual environment and caches local. Large generated datasets should be
reproducible from scripts; choose an artifact-storage approach if distribution is needed.

## First implementation milestone

Completed:

- Obtained original c17/c432 netlists with [provenance and checksums](data/README.md).
- Implemented a loader that preserves input/output order, sorts gates by dependency,
  and rejects malformed wiring, cycles, unknown gates, and invalid gate arities.
- Implemented fault-free, two-valued, zero-delay combinational logic simulation.
- Compared every c17 input pattern with independently simplified Boolean equations.
- Added the complete [c17 schematic](results/c17_circuit.svg) and dot/plus/overbar
  equation derivations to notebook 01; regenerate the figure with `python scripts/draw_c17.py`.
- Checked c432's structure at this initial milestone; the later milestone below
  adds sampled independent checks of both healthy and faulty outputs.

Run the validation and correctness tests from the repository root:

```bash
python scripts/validate_c17.py
python -m pytest -q
ruff check src scripts tests notebooks
```

The validation command writes the complete 32-row comparison to
`results/c17_validation.json`. The notebook explains the reference equations and
shows every comparison. It can be rerun using the project environment.

The simulation API accepts a positional input vector in `circuit.inputs` order,
or a mapping containing exactly those input names. It returns a fresh dictionary
with the value of every primary input and gate output:

```python
from dft_effectiveness import read_bench, simulate

# Load c17 and preserve the order of its declared ports.
circuit = read_bench("data/raw/c17.bench")
# Simulate one pattern in the original primary-input declaration order.
values = simulate(circuit, [1, 0, 1, 0, 1])
# Extract the two primary outputs in declaration order; the result is (1, 1).
outputs = tuple(values[name] for name in circuit.outputs)  # (1, 1)
```

Supported primitives are AND, NAND, OR, NOR, XOR, XNOR, NOT, and BUF/BUFF.
Multi-input XOR/XNOR use parity semantics. Sequential elements, constant sources,
unknown values, and propagation delays remain unsupported.

## Single stuck-at milestone and pilot

The [versioned fault model](docs/fault-model.md) includes a stuck-at-0 and stuck-at-1
fault at each primary-input/gate-output stem, plus individual receiver branches
for signals with multiple receivers. It has **34 c17 faults** and **864 c432 faults**.
No fault collapsing or cross-pattern fault dropping is applied to this universe.
`simulate_fault` returns primary outputs; `detect_faults` returns an immutable
set of every fault detected by that candidate.

The default detector now uses **deductive fault simulation**: evaluate healthy
logic once, then propagate sets of faults that would flip each signal. The gate
rules include intersection/difference for controlling inputs and symmetric
difference for XOR/XNOR, preserving reconvergent-fanout behavior. See the
[algorithm and propagation table](docs/fault-model.md#deductive-implementation).
`deductive_output_faults` returns the per-output sets. `simulate_fault` still
evaluates one explicit fault, and `detect_faults_serial` retains the original
serial detector for validation and timing comparisons.

```python
from dft_effectiveness import Fault, detect_faults, read_bench, simulate_fault

# Read the original small benchmark without modifying it.
circuit = read_bench("data/raw/c17.bench")
# Supply one bit per primary input in declaration order.
pattern = (1, 0, 1, 0, 1)
# Force internal signal 11 to zero for every receiver of that signal.
faulty_outputs = simulate_fault(circuit, pattern, Fault("stem:11", 0))
# Retain every detected fault, including overlaps with other patterns' detection sets.
detected = detect_faults(circuit, pattern)
```

The independent reference translates raw BENCH text with a separate parser into
native Verilog operators and single-fault switches. Icarus Verilog 12.0 evaluates
the resulting circuit. It does not reuse the Python parser or gate evaluator.
Checks compare fault identities, port order, healthy outputs, and every faulty
output vector for both Python algorithms. The counts below are per algorithm;
each report records serial and deductive mismatches separately. Saved results include:

- [c17 fault validation](results/c17_fault_validation.json): all 32 input patterns,
  all 34 faults, and healthy operation: **1,120 output-vector comparisons**.
- [c432 fault validation](results/c432_fault_validation.json): two extreme patterns
  plus 64 seeded random patterns and all 864 faults: **57,090 comparisons**.
  This is a sampled check, not exhaustive validation of 2^36 inputs.
- [Gate/branch fixture](results/gates_and_branches_fault_validation.json): all
  eight patterns of a synthetic circuit exercising every supported primitive,
  repeated pins, and primary-output branches.

Install Icarus through your platform's package manager, or on Linux x86-64 run:

```bash
# Extract a checksum-pinned official Ubuntu package into the ignored project cache.
bash scripts/setup_iverilog.sh
```

The local installer needs no root access and makes no system-package changes.
It uses Ubuntu's `iverilog_12.0-2build2_amd64.deb`; its source URL and SHA-256 are
pinned in the script. Other installations can use `IVERILOG`, `VVP`, and optionally
`IVERILOG_BASE` to specify tool paths.

Regenerate the evidence and pilot:

```bash
# Cross-check the current Python implementation against independent Verilog results.
.venv/bin/python scripts/validate_faults.py
# Generate all 1,000 candidate labels and initial coverage comparisons.
.venv/bin/python scripts/run_pilot.py
# Check implementation and labeling invariants.
.venv/bin/python -m pytest -q
# Check Python source and notebook code for lint errors.
.venv/bin/ruff check src scripts tests notebooks
```

The pilot refuses stale validation evidence when source hashes or benchmark bytes
change. Candidate seed **20261109** is separate from validation seed **99173**.
Every candidate retains its input vector, complete detection set, total count,
and measured simulation time. Bulk records live in ignored
`data/processed/c432_pilot.jsonl`; the [small summary](results/c432_pilot_summary.json)
and [coverage figure](results/c432_pilot_coverage.png) are versioned.

Coverage uses the entire 864-fault denominator. The random baseline summarizes
30 orderings of one candidate pool; its min–max band is not a confidence interval.
Known-count sorting and greedy new-coverage ordering use post-simulation labels
and are informed diagnostics. Greedy is not guaranteed globally optimal. These
curves do not establish ML benefit or runtime savings. Reported runtimes are
machine-dependent. The held-out ranking experiment below measures feature extraction,
model inference, ordering and prefix simulation.

The saved pilot detects **853/864 faults (98.73%)** across 1,000 candidates. The
remaining 11 are undetected by this pool, not proven untestable. At 50 patterns,
known-count ordering covers 662 faults, compared with a random-order mean of
742.57 and greedy coverage of 853. Even perfect total-count prediction would
not necessarily prioritize complementary patterns well; evaluate actual unique
coverage when choosing the ML objective. These observations concern this one pool.

The following milestones provide the features and held-out c432 rankings.
Later sections report cross-circuit validation and empirical rarity under
independent uniform input sampling.

To measure the simulator change, run `.venv/bin/python scripts/benchmark_fault_simulators.py`.
The [timing report](results/c432_simulator_benchmark.json) compares three alternating
runs per algorithm on the same 256 seeded c432 patterns and checks exact full-set
equality. Timings include healthy evaluation and detection-set construction, but
exclude parsing, initial universe enumeration, equality checks, and file I/O.
Notebook 02 displays the report. This measures simulator implementation performance;
it does not demonstrate any ML-ranking benefit or guarantee the same ratio on other circuits.

## Feature extraction milestone

The [versioned feature schema](docs/features.md) defines 35 columns using circuit
structure, the candidate's input bits, and one healthy simulation: 19 topology
columns and 16 pattern-dependent summaries. It includes input/output one-fractions,
gate-type and depth-group statistics, and fanout/depth-weighted healthy values.
It accepts no fault labels and fits no population statistics. Every candidate is
retained, including duplicates if present. No model is trained at this milestone.

```bash
# Regenerate the same 1,000 c432 candidates and extract features without reading labels.
.venv/bin/python scripts/extract_features.py
# Execute the beginner walkthrough and save its tables and distribution figure.
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/03_feature_extraction.ipynb
```

The bulk CSV and sidecar metadata are ignored under `data/processed/`. The
[small summary](results/c432_feature_summary.json) records schema, source and
candidate fingerprints, column diagnostics, and extraction runtime. Use
`FEATURE_NAMES` to select numeric model inputs; `pattern_id` and raw `inputs`
are metadata. All 35 columns remain in the table, including constants; future
learned transformations must use training data only. See the
[executed notebook](notebooks/03_feature_extraction.ipynb) for a hand-calculated
example and [label-free distributions](results/c432_feature_distributions.png).

## Held-out c432 ranking experiment

Run `.venv/bin/python scripts/run_ranking_experiment.py` to regenerate the fixed
750/250 development split, fit the selected models, freeze independent test
rankings, and verify three ordered simulation replays for each of five methods.
All methods reached 852 of 864 faults on the complete test pool. Random forest
had the smallest count RMSE (9.70 faults) and covered 625 distinct faults at 50
patterns. The report gives all eight budgets and measured costs to 90%, 95% and
98% coverage. [Experiment report](docs/ranking-experiment.md) ·
[Executed notebook 04](notebooks/04_ml_ranking_experiment.ipynb) ·
[Compact results](results/c432_ranking_summary.json)

The [five-pool c432 replication](docs/c432-five-pools.md) applies these fixed
models to 5,000 fresh candidates. It reports distinct coverage after 50 patterns,
patterns and measured time to 98%, and the position of seed 0 among 30 random
orders on each pool. Reproduce it with `.venv/bin/python scripts/repeat_c432.py`.

## Cross-circuit development-family validation

The [held-circuit report](docs/cross-circuit.md) compares all five rankings on
fresh 1,000-pattern pools. The inner and outer splits both keep c499 and c1355
together. At 50 patterns, random forest exceeded the random mean on c499
(815 versus 775.53 faults). The random mean led on the other three circuits.
At 98% coverage the fastest measured methods differed by circuit, and the c1355
pool fell two faults short of the target. c1908 was held out of this study.

### Input diversity and normalized regression

A [paired follow-up](docs/diversity-fraction.md) measures farthest-first input
diversity, ridge and a shallow regression tree trained on per-circuit detection
fractions, and random ordering on the same four held-out pools. At 50 patterns,
diversity beat the random mean on three circuits, with all four results inside
the random permutation ranges. Diversity had the lowest measured time to 98% on
each of the three attainable pools, including 0.784 s on c880 versus 1.156 s
for random seed 0. Full settings, fold diagnostics, and timings are in the
[compact results](results/diversity_fraction_summary.json).

### Ranking for rare faults

With 4,096 independent reference patterns per circuit, the rare-fault classifier
found 27 of 33 rare faults on c432 in its first 50 patterns. The random mean was
6.3 and input diversity found one. On the held-out c499/c1355 family the classifier
found zero rare faults at that budget on either circuit. The report compares rare
and total coverage, positive-pattern retrieval, runtime and threshold sensitivity.
[Experiment report](docs/rare-faults.md) · [Results](results/rare_fault_summary.json)

### Frozen models for c1908

The development feature comparison and ten within-circuit training-label shuffles
are complete. The frozen total-fault models (ridge and a shallow tree) use the
input one-fraction. The rare-fault classifier uses all 35 features. Each pipeline
was refitted on 8,000 development rows. The final protocol reserves five uniform
1,000-pattern pools on c1908 for the final held-out evaluation.
[Development results](docs/development-freeze.md) · [Fitted pipelines](results/c1908_freeze_v1/manifest.json) · [Final protocol](configs/c1908_final_v1.json)

### Final c1908 results

Across five held-out pools, the frozen rare-fault classifier had the highest
early total and rare coverage on every pool. At 50 patterns it found 325.8 rare
faults on average, versus 79.2 for the 30-order random mean and 90.2 for input
diversity. Input-only ridge met the prespecified runtime criterion, reaching 95%
of pool-achievable coverage in 387.4 patterns and 2.528 s on average, versus
499.6 patterns and 3.218 s for timed random seed 0.
[Final report and figure](docs/c1908-final.md) · [Complete results](results/c1908_final_summary.json)

## Git workflow

Run these commands from the repository root:

```bash
git status
git add <files-you-changed>
git commit -m "Describe the change"
git push
```

Saving a file changes the local copy. `git commit` records a version locally;
`git push` sends committed changes to GitHub. Files are not synchronized automatically.
