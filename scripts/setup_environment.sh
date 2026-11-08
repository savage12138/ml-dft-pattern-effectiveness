#!/usr/bin/env bash
# Recreate the project environment on a machine with Python 3.12 installed.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
DFT_PYTHON="${DFT_PYTHON:-python3.12}"
"$DFT_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required"'

if [[ ! -d .venv ]]; then
    "$DFT_PYTHON" -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Existing .venv must use Python 3.12"'
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m ipykernel install --sys-prefix \
    --name ml-dft-pattern-effectiveness --display-name 'Python (ML DFT)'
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py

printf '%s\n' 'Setup complete. Use .venv/bin/python or activate .venv for subsequent commands.'
