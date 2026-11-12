#!/usr/bin/env bash
# Recreate the project environment on a machine with Python 3.12 installed.
set -euo pipefail

# Resolve the repository location from this script's own directory.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Run installation commands from the repository root.
cd "$PROJECT_ROOT"
# Allow a configured Python executable while defaulting to Python 3.12.
DFT_PYTHON="${DFT_PYTHON:-python3.12}"
# Reject a different Python major/minor version before creating an environment.
"$DFT_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required"'

# Create a virtual environment only when this checkout does not already have one.
if [[ ! -d .venv ]]; then
    # Install the isolated interpreter and package directory inside the project.
    "$DFT_PYTHON" -m venv .venv
# Finish the conditional environment-creation step.
fi
# Check that an existing environment also uses the required Python version.
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Existing .venv must use Python 3.12"'
# Reproduce the pinned scientific, notebook, demo, and development dependencies.
.venv/bin/python -m pip install -r requirements-lock.txt
# Make the local source importable without changing the pinned dependency versions.
.venv/bin/python -m pip install --no-deps -e .
# Register a notebook kernel inside this virtual environment.
.venv/bin/python -m ipykernel install --sys-prefix --name ml-dft-pattern-effectiveness --display-name 'Python (ML DFT)'
# Check installed-package dependency compatibility.
.venv/bin/python -m pip check
# Verify that all project libraries can actually be imported.
.venv/bin/python scripts/check_environment.py

# Explain which interpreter subsequent project commands should use.
printf '%s\n' 'Setup complete. Use .venv/bin/python or activate .venv for subsequent commands.'
