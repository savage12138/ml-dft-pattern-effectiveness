"""Compare healthy and single-fault outputs with independent Icarus Verilog results."""

import hashlib
import json
import random
from itertools import product
from pathlib import Path

from iverilog_reference import reference_outputs

from dft_effectiveness import (
    deductive_output_faults,
    fault_universe,
    read_bench,
    simulate,
    simulate_fault,
)


# Tie validation evidence to the exact simulator and independent reference source files.
def source_hashes(root):
    # Include the parser, logic evaluator, fault semantics, and reference-checking code.
    paths = [
        # Include this literal name or text in the surrounding collection.
        "src/dft_effectiveness/netlist.py",
        # Include this literal name or text in the surrounding collection.
        "src/dft_effectiveness/simulation.py",
        # Include this literal name or text in the surrounding collection.
        "src/dft_effectiveness/faults.py",
        # Include this literal name or text in the surrounding collection.
        "scripts/iverilog_reference.py",
        # Include this literal name or text in the surrounding collection.
        "scripts/validate_faults.py",
        # Include this literal name or text in the surrounding collection.
        "tests/fixtures/gates_and_branches.bench",
        # Finish the ordered collection of entries begun above.
    ]
    # Hash file bytes so changed implementations must be validated again before labeling.
    return {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


# Validate one original benchmark using all specified input patterns and faults.
def validate(source, patterns, root):
    # Load the production circuit separately from the reference Verilog translator.
    circuit = read_bench(source)
    # Enumerate the production model's fault universe using stable identifiers.
    faults = {fault.id: fault for fault in fault_universe(circuit)}
    # Run the independent parser, model generator, compiler, and Verilog simulator.
    inputs, outputs, identifiers, expected, version = reference_outputs(source, patterns, root)
    # Ensure both parsers agree on input and output declaration order.
    if tuple(inputs) != circuit.inputs or tuple(outputs) != circuit.outputs:
        # Stop rather than compare vectors with different meanings.
        raise ValueError("Python and Verilog port orders disagree.")
    # Compare the full universe so missing faults cannot masquerade as agreement.
    if set(identifiers) != set(faults):
        # Stop if either implementation omitted or added a fault site.
        raise ValueError("Python and Verilog fault universes disagree.")
    # Keep detailed mismatches for diagnosis instead of reporting only a pass/fail bit.
    mismatches = []
    # Retain one complete detected-fault set for every checked pattern.
    detections = []
    # Track the total number of output-vector comparisons made.
    comparisons = 0
    # Visit the reference patterns in their original order.
    for pattern_id, bits in enumerate(patterns):
        # Evaluate the production simulator without an injected fault.
        healthy_values = simulate(circuit, bits)
        # Observe its healthy primary outputs in declaration order.
        healthy = tuple(healthy_values[signal] for signal in circuit.outputs)
        # Run one deductive pass to find which faults flip each observed output.
        output_lists = deductive_output_faults(circuit, bits)
        # Prepare a fresh list of detected identifiers for this pattern alone.
        detected = []
        # Include healthy mode (-1) as well as each independently enumerated fault.
        for fault_id in range(-1, len(identifiers)):
            # Compute the retained serial reference output vector for the selected mode.
            serial = (
                # Use this current value in the surrounding expression.
                healthy
                # Keep this value only when the condition in the expression is satisfied.
                if fault_id == -1
                # Choose this alternative value when the preceding condition is false.
                else simulate_fault(circuit, bits, faults[identifiers[fault_id]])
                # Close the function arguments or grouped expression begun above.
            )
            # Healthy mode has no activated fault; other modes use the independent identifier.
            fault = None if fault_id == -1 else faults[identifiers[fault_id]]
            # Reconstruct the faulty vector by flipping outputs whose deductive lists contain it.
            deductive = tuple(
                # Supply the next value or argument in the operation begun above.
                bit ^ int(fault in output_lists[name])
                # Generate one item for each value in this sequence.
                for name, bit in zip(circuit.outputs, healthy, strict=True)
            # Close the function arguments or grouped expression begun above.
            )
            # Retrieve the separately simulated native-Verilog output vector.
            reference = expected[(pattern_id, fault_id)]
            # Count every healthy and faulty output-vector comparison.
            comparisons += 1
            # Compare both Python algorithms with the separately evaluated Verilog model.
            for engine, actual in (("deductive", deductive), ("serial", serial)):
                # Record each disagreement with its algorithm name for diagnosis.
                if actual != reference:
                    # Preserve the complete input, fault identity, and conflicting output vectors.
                    mismatches.append(
                        # Begin a dictionary that associates field names with their values.
                        {
                            # Set the 'engine' field to the corresponding value or calculation.
                            "engine": engine,
                            # Set the 'pattern' field to the corresponding value or calculation.
                            "pattern": list(bits),
                            # Set the 'fault' field to the corresponding value or calculation.
                            "fault": "healthy" if fault_id == -1 else identifiers[fault_id],
                            # Set the 'python' field to the corresponding value or calculation.
                            "python": actual,
                            # Set the 'verilog' field to the corresponding value or calculation.
                            "verilog": reference,
                        # Finish the named collection of fields begun above.
                        }
                    # Close the function arguments or grouped expression begun above.
                    )
            # Count a fault only when the independent reference observes an output change.
            if fault_id >= 0 and reference != expected[(pattern_id, -1)]:
                # Retain the full set of detections, even if earlier patterns detected them.
                detected.append(identifiers[fault_id])
        # Save the candidate vector and all of its detected faults.
        detections.append({"pattern": "".join(map(str, bits)), "detected_faults": detected})
    # Build a small, reproducible report with explicit validation scope.
    return {
        # Set the 'circuit' field to the corresponding value or calculation.
        "circuit": circuit.name,
        # Set the 'netlist_sha256' field to the corresponding value or calculation.
        "netlist_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        # Set the 'reference_tool' field to the corresponding value or calculation.
        "reference_tool": version,
        # Set the 'fault_model' field to the corresponding value or calculation.
        "fault_model": "docs/fault-model.md version 1",
        # Set the 'patterns_checked' field to the corresponding value or calculation.
        "patterns_checked": len(patterns),
        # Record the full modeled fault count used as the coverage denominator.
        "fault_count": len(faults),
        # Set the 'output_vectors_compared' field to the corresponding value or calculation.
        "output_vectors_compared": comparisons,
        # Clarify that each algorithm was compared on all of the cases counted above.
        "comparison_scope": "output_vectors_compared per engine, including healthy mode",
        # Record independent success or failure for the default deductive implementation.
        "deductive_mismatch_count": sum(row["engine"] == "deductive" for row in mismatches),
        # Record independent success or failure for the retained serial reference.
        "serial_mismatch_count": sum(row["engine"] == "serial" for row in mismatches),
        # Record how many output comparisons disagreed with the independent reference.
        "mismatch_count": len(mismatches),
        # Set the 'mismatches' field to the corresponding value or calculation.
        "mismatches": mismatches,
        # Set the 'fault_ids' field to the corresponding value or calculation.
        "fault_ids": sorted(faults),
        # Set the 'unique_faults_detected' field to the corresponding value or calculation.
        "unique_faults_detected": len(
            # Supply the next value or argument in the operation begun above.
            set().union(*(set(row["detected_faults"]) for row in detections))
            # Close the function arguments or grouped expression begun above.
        ),
        # Set the 'pattern_detections' field to the corresponding value or calculation.
        "pattern_detections": detections,
        # Finish the named collection of fields begun above.
    }


# Run the exhaustive small-circuit check and a separate larger-circuit reference sample.
def main():
    # Locate the repository regardless of the caller's working directory.
    root = Path(__file__).resolve().parents[1]
    # Read the committed source checksums before accepting any benchmark content.
    hashes = dict(
        # Supply the next value or argument in the operation begun above.
        line.split()[::-1]
        # Generate one item for each value in this sequence.
        for line in (root / "data/raw/SHA256SUMS").read_text().splitlines()
        # Close the function arguments or grouped expression begun above.
    )
    # Fix a reference-only seed that differs from the later pilot candidate seed.
    seed = 99173
    # Create a private random generator so unrelated code cannot change this sample.
    rng = random.Random(seed)
    # Test every small-circuit pattern and two extremes plus 64 random c432 patterns.
    patterns = {
        # Set the 'c17' field to the corresponding value or calculation.
        "c17": list(product((0, 1), repeat=5)),
        # Set the 'c432' field to the corresponding value or calculation.
        "c432": [(0,) * 36, (1,) * 36]
        # Append these additional values to the expression on the preceding line.
        + [tuple(rng.randrange(2) for _ in range(36)) for _ in range(64)],
        # Finish the named collection of fields begun above.
    }
    # Remember whether either circuit disagreed with the independent reference.
    failed = False
    # Process each benchmark with its appropriate validation pattern set.
    for name, candidates in patterns.items():
        # Locate the original raw netlist without rewriting it.
        source = root / f"data/raw/{name}.bench"
        # Refuse changed source bytes before running either simulator.
        if hashlib.sha256(source.read_bytes()).hexdigest() != hashes[f"data/raw/{name}.bench"]:
            # Require an explicit provenance review before accepting a changed benchmark.
            raise ValueError(f"{name} source checksum changed.")
        # Compare every healthy and single-fault output for these reference patterns.
        report = validate(source, candidates, root)
        # Bind this evidence to the exact source files present during the comparison.
        report["source_sha256"] = source_hashes(root)
        # Record how the tested population was chosen and the limit of the evidence.
        report["scope"] = (
            # Include this literal name or text in the surrounding collection.
            "All 32 binary input patterns"
            # Keep this value only when the condition in the expression is satisfied.
            if name == "c17"
            # Choose this alternative value when the preceding condition is false.
            else "Two extremes plus 64 seeded random patterns; not exhaustive"
            # Close the function arguments or grouped expression begun above.
        )
        # Record a seed only for the circuit whose reference sample is random.
        report["reference_seed"] = None if name == "c17" else seed
        # Keep complete small-circuit detections, but omit bulk larger-circuit rows from Git.
        if name == "c432":
            # The tested c432 vectors remain recorded to make the sample inspectable.
            report["patterns"] = [row["pattern"] for row in report.pop("pattern_detections")]
        # Choose a separate result file so fault-free validation remains available.
        destination = root / f"results/{name}_fault_validation.json"
        # Save both successful and failed comparisons for review.
        destination.write_text(json.dumps(report, indent=2) + "\n")
        # Print a concise summary of the independent comparison.
        print(
            # Supply this readable text, inserting calculated values where braces appear.
            f"{name}: {report['patterns_checked']} patterns, {report['fault_count']} faults, "
            # Supply this readable text, inserting calculated values where braces appear.
            f"{report['output_vectors_compared']} output comparisons, {report['mismatch_count']} mismatches.",
            # Configure this call's flush option.
            flush=True,
            # Close the function arguments or grouped expression begun above.
        )
        # Preserve failure status even if the other circuit later passes.
        failed = failed or report["mismatch_count"] > 0
    # Independently check every supported gate and special fanout case on a tiny fixture.
    fixture = root / "tests/fixtures/gates_and_branches.bench"
    # Enumerate all eight possible patterns for this three-input synthetic circuit.
    fixture_report = validate(fixture, list(product((0, 1), repeat=3)), root)
    # Record the exact code and fixture bytes used in the independent check.
    fixture_report["source_sha256"] = source_hashes(root)
    # Explain why this fixture supplements the two benchmark checks.
    fixture_report["scope"] = "All 8 patterns; every supported gate, repeated pins, output branches"
    # Save inspectable detections for this complete small-circuit comparison.
    (root / "results/gates_and_branches_fault_validation.json").write_text(
        # Supply the next value or argument in the operation begun above.
        json.dumps(fixture_report, indent=2) + "\n"
        # Close the function arguments or grouped expression begun above.
    )
    # Include fixture mismatches in the process's final success or failure status.
    failed = failed or fixture_report["mismatch_count"] > 0
    # Report the outcome separately so its scope is clear.
    print(
        # Supply this readable text, inserting calculated values where braces appear.
        f"Gate/branch fixture: {fixture_report['output_vectors_compared']} comparisons, "
        # Supply this readable text, inserting calculated values where braces appear.
        f"{fixture_report['mismatch_count']} mismatches.",
        # Configure this call's flush option.
        flush=True,
        # Close the function arguments or grouped expression begun above.
    )
    # Make automation reject any mismatch rather than merely saving a report.
    if failed:
        # Return a failing process exit status to the shell or notebook.
        raise SystemExit(1)


# Run the validation only when this file is launched as a script.
if __name__ == "__main__":
    # Start the reproducible independent cross-check.
    main()
