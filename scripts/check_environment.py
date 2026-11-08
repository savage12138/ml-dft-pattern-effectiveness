"""Check that the project and its development dependencies can be imported."""

import importlib
import os
import sys
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(f"Use Python 3.12; current interpreter is {sys.version.split()[0]}.")

    packages = {
        "ml-dft-pattern-effectiveness": "dft_effectiveness",
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "scikit-learn": "sklearn",
        "matplotlib": "matplotlib",
        "jupyterlab": "jupyterlab",
        "ipykernel": "ipykernel",
        "gradio": "gradio",
        "pytest": "pytest",
        "ruff": "ruff",
    }
    print(f"Python {sys.version.split()[0]}: {sys.executable}")
    for distribution, module in packages.items():
        importlib.import_module(module)
        print(f"{distribution}: {version(distribution)}")
    print("Environment check passed. Simulator validation is a separate next step.")


if __name__ == "__main__":
    main()
