"""Write the complete c17 truth table and independent reference comparison."""

import hashlib
import json
from itertools import product
from pathlib import Path

from dft_effectiveness import read_bench, simulate


# Compute c17 outputs from handwritten equations independent of the gate evaluator.
def reference_outputs(bits: tuple[int, ...]) -> tuple[int, int]:
    """Hand-derived output equations, independent of the parser/gate evaluator.

    For input order 1, 2, 3, 6, 7, De Morgan's law gives:
        output 22 = (x1 AND x3) OR (x2 AND NOT(x3 AND x6))
        output 23 = (x2 OR x7) AND NOT(x3 AND x6)
    This is a fault-free oracle, not an external simulator or a fault oracle.
    """
    # Assign the five input bits to names used in the handwritten equations.
    a, b, c, d, e = bits
    # Evaluate both simplified output equations with independent bitwise logic.
    return (a & c) | (b & (1 - (c & d))), (b | e) & (1 - (c & d))


# Group this script's main actions into one callable entry point.
def main() -> None:
    # Locate the repository independently of the current working directory.
    root = Path(__file__).resolve().parents[1]
    # Locate the original source netlist without changing its contents.
    source = root / "data/raw/c17.bench"
    # Calculate a SHA-256 fingerprint of the actual source file bytes.
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    # Store the independent expected values for the comparison below.
    expected_hashes = {
        # Store path for use in the following steps.
        path: sha
        # Generate one item for each value in this sequence.
        for sha, path in (
            # Supply the next value or argument in the operation begun above.
            line.split() for line in (root / "data/raw/SHA256SUMS").read_text().splitlines()
        # Close the function arguments or grouped expression begun above.
        )
    # Finish the named collection of fields begun above.
    }
    # Run the following block only when this condition is satisfied.
    if digest != expected_hashes["data/raw/c17.bench"]:
        # Stop with a descriptive error instead of silently accepting invalid data.
        raise SystemExit("c17 checksum differs from the recorded source; inspect it first.")
    # Load or construct the circuit used by the following simulation or check.
    circuit = read_bench(source)
    # Run the following block only when this condition is satisfied.
    if circuit.inputs != ("1", "2", "3", "6", "7") or circuit.outputs != ("22", "23"):
        # Stop with a descriptive error instead of silently accepting invalid data.
        raise SystemExit("The c17 reference requires the original input/output declaration order.")

    # Start an ordered collection of result records.
    rows = []
    # Repeat the indented steps for each item in this sequence.
    for bits in product((0, 1), repeat=5):
        # Calculate and store the simulator result for comparison or display.
        values = simulate(circuit, bits)
        # Calculate and store the simulator result for comparison or display.
        actual = tuple(values[name] for name in circuit.outputs)
        # Store the independent expected values for the comparison below.
        expected = reference_outputs(bits)
        # Append this record to the ordered collection without discarding earlier entries.
        rows.append(
            # Begin a dictionary that associates field names with their values.
            {
                # Set the 'inputs' field to the corresponding value or calculation.
                "inputs": "".join(map(str, bits)),
                # Set the 'simulated_outputs' field to the corresponding value or calculation.
                "simulated_outputs": "".join(map(str, actual)),
                # Set the 'reference_outputs' field to the corresponding value or calculation.
                "reference_outputs": "".join(map(str, expected)),
                # Set the 'match' field to the corresponding value or calculation.
                "match": actual == expected,
            # Finish the named collection of fields begun above.
            }
        # Close the function arguments or grouped expression begun above.
        )

    # Store mismatches for use in the following steps.
    mismatches = sum(not row["match"] for row in rows)
    # Collect or load the named result fields used to document this run.
    report = {
        # Set the 'circuit' field to the corresponding value or calculation.
        "circuit": "c17",
        # Set the 'netlist' field to the corresponding value or calculation.
        "netlist": "data/raw/c17.bench",
        # Set the 'sha256' field to the corresponding value or calculation.
        "sha256": digest,
        # Set the 'input_order' field to the corresponding value or calculation.
        "input_order": list(circuit.inputs),
        # Set the 'output_order' field to the corresponding value or calculation.
        "output_order": list(circuit.outputs),
        # Set the 'gate_count' field to the corresponding value or calculation.
        "gate_count": len(circuit.gates),
        # Set the 'reference' field to the corresponding value or calculation.
        "reference": "Hand-derived, simplified Boolean output equations",
        # Set the 'patterns_checked' field to the corresponding value or calculation.
        "patterns_checked": len(rows),
        # Set the 'mismatches' field to the corresponding value or calculation.
        "mismatches": mismatches,
        # Set the 'scope' field to the corresponding value or calculation.
        "scope": "Fault-free c17 only; no stuck-at fault simulation or external-tool validation",
        # Set the 'truth_table' field to the corresponding value or calculation.
        "truth_table": rows,
    # Finish the named collection of fields begun above.
    }
    # Choose the output file where the reproducible result will be saved.
    destination = root / "results/c17_validation.json"
    # Create the output directory if it does not already exist.
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Save the generated text to the selected file.
    destination.write_text(json.dumps(report, indent=2) + "\n")
    # Show the result or progress message in the terminal or notebook output.
    print(f"c17: checked {len(rows)} patterns; {mismatches} mismatches.")
    # Show the result or progress message in the terminal or notebook output.
    print(f"Saved {destination.relative_to(root)}")
    # Run the following block only when this condition is satisfied.
    if mismatches:
        # Exit with a failure status so automated callers cannot mistake this run for success.
        raise SystemExit(1)


# Run the following entry point only when this file is launched directly.
if __name__ == "__main__":
    # Start the script's main sequence of work.
    main()
