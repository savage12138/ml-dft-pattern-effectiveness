"""Check the three newly acquired development circuits against independent native Verilog."""

from pathlib import Path

import run_ranking_experiment as ranking
from validate_faults import source_hashes, validate

from dft_effectiveness import read_bench
from dft_effectiveness.ranking import generate_patterns

# Use the same checkout for the pinned raw bytes, configuration and output reports.
ROOT = Path(__file__).resolve().parents[1]


# Check the added benchmarks without changing the historical c432 evidence.
def main():
    # Read the predeclared sample sizes and seeds.
    protocol = ranking.read_json(ROOT / "configs/cross_circuit_v1.json")
    # Keep the cross-circuit checksum manifest separate from the fingerprinted pilot manifest.
    manifest = ROOT / "data/raw/SHA256SUMS.cross-circuit"
    # Map each repository-relative path to its expected raw-byte digest.
    checksums = dict(line.split()[::-1] for line in manifest.read_text().splitlines())
    # Validate each new circuit independently of the ML experiment.
    for name, seed in protocol["reference_seeds"].items():
        # Use the USC source file directly in both independent parsers.
        relative = f"data/raw/{name}.bench"
        # Resolve the filename before validating its bytes.
        path = ROOT / relative
        # Reject a changed benchmark before simulation.
        if ranking.file_hash(path) != checksums[relative]:
            # Identify the source of the mismatch.
            raise ValueError(f"Raw BENCH checksum changed: {name}")
        # Read the structural metadata using the production parser.
        circuit = read_bench(path)
        # Include the two extreme vectors even if typical random inputs miss their behavior.
        width = len(circuit.inputs)
        # Keep the reference vectors independent of training and ranking pools.
        patterns = [(0,) * width, (1,) * width] + generate_patterns(width, protocol["reference_random_count"], seed)
        # Check healthy operation and every possible single fault on every reference input.
        report = validate(path, patterns, ROOT)
        # Require equality for serial, deductive and native-Verilog output vectors.
        if report["mismatch_count"]:
            # Stop with an example so faulty labels cannot reach the learning stage.
            raise ValueError(f"{name}: {report['mismatches'][:1]}")
        # Keep reference inputs and aggregate observations in the tracked report.
        report["patterns"] = [row["pattern"] for row in report.pop("pattern_detections")]
        # Save the seed alongside the actual checked vectors.
        report["reference_seed"] = seed
        # Record the simulator and independent translator hashes at validation time.
        report["source_sha256"] = source_hashes(ROOT)
        # Include input/output/gate counts obtained by actual BENCH parsing.
        report["structure"] = {"inputs": width, "outputs": len(circuit.outputs), "gates": len(circuit.gates)}
        # Retain the exact validated fault universe as well as the counts.
        ranking.save_json(ROOT / f"results/{name}_fault_validation.json", report)
        # Print a progress marker only after the independent checks passed.
        print(f"{name}: {report['output_vectors_compared']} comparisons per engine, zero mismatches.", flush=True)


# Run the reference checks when this file is used as a command.
if __name__ == "__main__":
    # Execute all three validations using the repository environment.
    main()
