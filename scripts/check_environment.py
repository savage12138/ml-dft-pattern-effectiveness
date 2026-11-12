"""Check that the project and its development dependencies can be imported."""

import importlib
import os
import sys
from importlib.metadata import version
from pathlib import Path


# Group this script's main actions into one callable entry point.
def main() -> None:
    # Locate the repository independently of the current working directory.
    root = Path(__file__).resolve().parents[1]
    # Set a local cache location only if the user has not already configured one.
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    # Run the following block only when this condition is satisfied.
    if sys.version_info[:2] != (3, 12):
        # Stop with a descriptive error instead of silently accepting invalid data.
        raise SystemExit(f"Use Python 3.12; current interpreter is {sys.version.split()[0]}.")

    # Map installed package names to their Python import names for verification.
    packages = {
        # Set the 'ml-dft-pattern-effectiveness' field to the corresponding value or calculation.
        "ml-dft-pattern-effectiveness": "dft_effectiveness",
        # Set the 'numpy' field to the corresponding value or calculation.
        "numpy": "numpy",
        # Set the 'pandas' field to the corresponding value or calculation.
        "pandas": "pandas",
        # Set the 'scipy' field to the corresponding value or calculation.
        "scipy": "scipy",
        # Set the 'scikit-learn' field to the corresponding value or calculation.
        "scikit-learn": "sklearn",
        # Set the 'matplotlib' field to the corresponding value or calculation.
        "matplotlib": "matplotlib",
        # Set the 'jupyterlab' field to the corresponding value or calculation.
        "jupyterlab": "jupyterlab",
        # Set the 'ipykernel' field to the corresponding value or calculation.
        "ipykernel": "ipykernel",
        # Set the 'gradio' field to the corresponding value or calculation.
        "gradio": "gradio",
        # Set the 'pytest' field to the corresponding value or calculation.
        "pytest": "pytest",
        # Set the 'ruff' field to the corresponding value or calculation.
        "ruff": "ruff",
    # Finish the named collection of fields begun above.
    }
    # Show the result or progress message in the terminal or notebook output.
    print(f"Python {sys.version.split()[0]}: {sys.executable}")
    # Repeat the indented steps for each item in this sequence.
    for distribution, module in packages.items():
        # Try importing this package to verify that the installed environment can load it.
        importlib.import_module(module)
        # Show the result or progress message in the terminal or notebook output.
        print(f"{distribution}: {version(distribution)}")
    # Show the result or progress message in the terminal or notebook output.
    print("Environment check passed. Simulator validation is a separate next step.")


# Run the following entry point only when this file is launched directly.
if __name__ == "__main__":
    # Start the script's main sequence of work.
    main()
