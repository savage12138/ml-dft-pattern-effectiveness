# ML for DFT Pattern Effectiveness

ECE 8803 project investigating whether inexpensive machine-learning predictions can
prioritize candidate test patterns before exhaustive single stuck-at fault simulation.

The study compares ridge regression and shallow decision trees with random ordering,
structural heuristics, and informed post-simulation references. It does not assume
that ML will outperform simpler methods.

**Status:** repository and development environment setup complete; original c17
and c432 BENCH netlists acquired with provenance and checksums. See the
[data documentation](data/README.md). No simulator, training dataset, or
experimental results have been implemented yet.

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
installation on other platforms should be verified separately.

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

1. Obtain c17/c432 netlists and record sources and checksums.
2. Specify fault sites, fanout-branch treatment, and fault collapsing policy.
3. Validate fault-free outputs and fault detection independently on c17.
4. Label 1,000 seeded c432 candidates without filtering ineffective patterns.
5. Plot cumulative unique coverage for random and informed reference orderings.

Simulator selection (Fault or a validated equivalent) remains open. Gradio is
installed for the later demonstration, but no demo application exists yet.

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
