# ML for DFT Pattern Effectiveness

ECE 8803 project investigating whether inexpensive machine-learning predictions can
prioritize candidate test patterns before exhaustive single stuck-at fault simulation.

The study compares ridge regression and shallow decision trees with random ordering,
structural heuristics, and informed post-simulation references. It does not assume
that ML will outperform simpler methods.

**Status:** initial fault-free simulation milestone complete. The BENCH loader
accepts c17 and c432, and the simulator matches independently simplified c17
output equations for all 32 input combinations. See the
[executed walkthrough](notebooks/01_circuit_simulation.ipynb) and
[validation results](results/c17_validation.json). Stuck-at fault simulation,
external-tool cross-checks, training datasets, and ML experiments remain to be built.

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

## Environment

Use Python **3.12** and a project-local virtual environment. The committed
`requirements-lock.txt` records the resolved environment, including notebook,
demo, and development dependencies. It was generated on macOS with Apple Silicon;
the macOS-only `appnope` dependency has a platform marker. Installation on Linux
still needs verification in the cloud environment.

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

The repository is private, so cloning and pushing require GitHub authentication.
Use `gh auth login` and `gh auth setup-git` if Git access is not already configured.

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

Use this same private GitHub repository for cloud work. The local .venv is not
copied to the cloud; install a separate environment there from the committed files.
The repository's [AGENTS.md](AGENTS.md) records commands and scientific constraints
for a fresh agent session.

According to the [official cloud environment guide](https://learn.chatgpt.com/docs/environments/cloud-environments),
create an environment through **Work in > Cloud > Create environment** (or
**Settings > Codex Cloud > Environments**), select this repository, and choose
**Get started**. Let Codex prepare the setup, then review the results and publish
the environment. Keep its access set to **Only me** for this private project.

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

Repository preparation is complete; this documentation does not mean a cloud
environment has already been created or tested.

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
- Checked c432's structure; its output function has not yet been independently checked.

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

circuit = read_bench("data/raw/c17.bench")
values = simulate(circuit, [1, 0, 1, 0, 1])
outputs = tuple(values[name] for name in circuit.outputs)  # (1, 1)
```

Supported primitives are AND, NAND, OR, NOR, XOR, XNOR, NOT, and BUF/BUFF.
Multi-input XOR/XNOR use parity semantics. Sequential elements, constant sources,
unknown values, propagation delays, and fault injection are not supported yet.

Next:

1. Specify fault sites, fanout-branch treatment, and fault collapsing policy.
2. Implement single stuck-at fault simulation and independently validate detection.
3. Cross-check against an independent simulator before generating ML labels.
4. Label 1,000 seeded c432 candidates without filtering ineffective patterns.
5. Plot cumulative unique coverage for random and informed reference orderings.

The dataset-labeling simulator (Fault or a validated equivalent) is not yet
selected. The current Python implementation is the fault-free foundation.
Gradio is installed for the later demonstration, but no demo application exists yet.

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
