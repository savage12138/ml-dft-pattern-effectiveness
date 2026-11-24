"""Validate the pinned final circuit against native Verilog on the reserved validation vectors."""

from pathlib import Path

import run_ranking_experiment as ranking
from validate_faults import source_hashes, validate

from dft_effectiveness import read_bench
from dft_effectiveness.ranking import generate_patterns

# Resolve the published artifacts relative to the checkout.
ROOT = Path(__file__).resolve().parents[1]
# Keep the final netlist in its original downloaded representation.
NETLIST = ROOT / "data/raw/c1908.bench"
# Keep independent reference evidence separate from evaluation data.
REPORT = ROOT / "results/c1908_fault_validation.json"


# Reject a changed netlist before parsing or simulating it.
def checked_circuit():
    # Read the original source acquisition digest and path.
    digest, path = (ROOT / "data/raw/SHA256SUMS.c1908").read_text().split()
    # Check both the named artifact and the exact original bytes.
    if path != NETLIST.relative_to(ROOT).as_posix() or ranking.file_hash(NETLIST) != digest:
        # A changed decomposition invalidates the fault universe and features.
        raise ValueError("Final circuit source differs from the pinned USC file")
    # Parse the validated original bytes in primary-port declaration order.
    return read_bench(NETLIST)


# Generate only the validation inputs named by the frozen protocol.
def validation_bits(width, settings):
    # Append independent uniform vectors after the two extreme inputs.
    return [(0,) * width, (1,) * width] + generate_patterns(width, settings["random_count"], settings["seed"])


# Check the production engines against independent fault enumeration and native Verilog outputs.
def main():
    # Use the committed validation seed and sample size.
    settings = ranking.read_json(ROOT / "configs/c1908_final_v1.json")["validation"]
    # Verify provenance and parse the circuit once to get its actual port width.
    circuit = checked_circuit()
    # Use exactly the input vectors reserved for comparison to the outside simulator.
    patterns = validation_bits(len(circuit.inputs), settings)
    # Exercise every fault and the healthy circuit for every validation vector.
    report = validate(NETLIST, patterns, ROOT)
    # Require exact agreement on all reference outputs before allowing evaluation.
    if report["mismatch_count"]:
        # Keep the first disagreement available to diagnose a failed comparison.
        raise ValueError(f"Independent c1908 validation failed: {report['mismatches'][:1]}")
    # Keep input identities and the complete universe in the small published result.
    report["patterns"] = [row["pattern"] for row in report.pop("pattern_detections")]
    # Bind the report to the tested implementation and original random sample.
    report.update(source_sha256=source_hashes(ROOT), reference_seed=settings["seed"])
    # Record actual parsed dimensions independently of the BENCH header.
    report["structure"] = {"inputs": len(circuit.inputs), "outputs": len(circuit.outputs), "gates": len(circuit.gates)}
    # Save evidence before the separate evaluation command accesses candidate pools.
    ranking.save_json(REPORT, report)
    # Report the number of exact complete-output comparisons made for each Python engine.
    print(f"Passed {report['output_vectors_compared']} comparisons per engine for {report['fault_count']} faults.", flush=True)


# Execute only the independent validation step from this command.
if __name__ == "__main__":
    # Run with the checked repository environment and Icarus toolchain.
    main()
