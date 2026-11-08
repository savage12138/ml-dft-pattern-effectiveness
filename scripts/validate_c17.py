"""Write the complete c17 truth table and independent reference comparison."""

import hashlib
import json
from itertools import product
from pathlib import Path

from dft_effectiveness import read_bench, simulate


def reference_outputs(bits: tuple[int, ...]) -> tuple[int, int]:
    """Hand-derived output equations, independent of the parser/gate evaluator.

    For input order 1, 2, 3, 6, 7, De Morgan's law gives:
        output 22 = (x1 AND x3) OR (x2 AND NOT(x3 AND x6))
        output 23 = (x2 OR x7) AND NOT(x3 AND x6)
    This is a fault-free oracle, not an external simulator or a fault oracle.
    """
    a, b, c, d, e = bits
    return (a & c) | (b & (1 - (c & d))), (b | e) & (1 - (c & d))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "data/raw/c17.bench"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    expected_hashes = {
        path: sha
        for sha, path in (
            line.split() for line in (root / "data/raw/SHA256SUMS").read_text().splitlines()
        )
    }
    if digest != expected_hashes["data/raw/c17.bench"]:
        raise SystemExit("c17 checksum differs from the recorded source; inspect it first.")
    circuit = read_bench(source)
    if circuit.inputs != ("1", "2", "3", "6", "7") or circuit.outputs != ("22", "23"):
        raise SystemExit("The c17 reference requires the original input/output declaration order.")

    rows = []
    for bits in product((0, 1), repeat=5):
        values = simulate(circuit, bits)
        actual = tuple(values[name] for name in circuit.outputs)
        expected = reference_outputs(bits)
        rows.append(
            {
                "inputs": "".join(map(str, bits)),
                "simulated_outputs": "".join(map(str, actual)),
                "reference_outputs": "".join(map(str, expected)),
                "match": actual == expected,
            }
        )

    mismatches = sum(not row["match"] for row in rows)
    report = {
        "circuit": "c17",
        "netlist": "data/raw/c17.bench",
        "sha256": digest,
        "input_order": list(circuit.inputs),
        "output_order": list(circuit.outputs),
        "gate_count": len(circuit.gates),
        "reference": "Hand-derived, simplified Boolean output equations",
        "patterns_checked": len(rows),
        "mismatches": mismatches,
        "scope": "Fault-free c17 only; no stuck-at fault simulation or external-tool validation",
        "truth_table": rows,
    }
    destination = root / "results/c17_validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"c17: checked {len(rows)} patterns; {mismatches} mismatches.")
    print(f"Saved {destination.relative_to(root)}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
