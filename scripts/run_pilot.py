"""Label 1,000 seeded c432 candidates and plot diagnostic coverage orderings."""

import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

from validate_faults import source_hashes

from dft_effectiveness import detect_faults, fault_universe, read_bench
from dft_effectiveness.coverage import cumulative_coverage, greedy_order


# Run a deterministic pilot while separately recording machine-dependent elapsed times.
def main():
    # Find the repository from the script location rather than the current directory.
    root = Path(__file__).resolve().parents[1]
    # Keep Matplotlib's writable cache inside the project.
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
    # Select a noninteractive backend suitable for cloud execution.
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Load the first development circuit from its original BENCH file.
    circuit = read_bench(root / "data/raw/c432.bench")
    # Compute all valid fault identifiers before generating any labels.
    universe = {fault.id for fault in fault_universe(circuit)}
    # Require the special-case reference fixture to pass on the current implementation too.
    fixture_check = json.loads(
        # Supply the next value or argument in the operation begun above.
        (root / "results/gates_and_branches_fault_validation.json").read_text()
    # Close the function arguments or grouped expression begun above.
    )
    # Refuse stale or failed evidence for gates and branch semantics.
    if fixture_check["mismatch_count"] or fixture_check["source_sha256"] != source_hashes(root):
        # Ask the caller to rerun validation rather than producing unsupported labels.
        raise ValueError("Run scripts/validate_faults.py successfully on the current code first.")
    # Require current, successful independent evidence for both validation circuits.
    for name in ("c17", "c432"):
        # Read the independent cross-check summary produced by validate_faults.py.
        validation = json.loads((root / f"results/{name}_fault_validation.json").read_text())
        # Hash the actual netlist used in this checkout.
        digest = hashlib.sha256((root / f"data/raw/{name}.bench").read_bytes()).hexdigest()
        # Refuse labels if code, source data, or reference agreement changed.
        if (
            # Supply the next value or argument in the operation begun above.
            validation["mismatch_count"] != 0
            # Also reject the operation if this additional invalid condition holds.
            or validation["netlist_sha256"] != digest
            # Also reject the operation if this additional invalid condition holds.
            or validation["source_sha256"] != source_hashes(root)
        # Supply the next value or argument in the operation begun above.
        ):
            # Direct the caller to regenerate evidence rather than accepting stale reports.
            raise ValueError(
                # Include this literal name or text in the surrounding collection.
                "Run scripts/validate_faults.py successfully on the current code first."
            # Close the function arguments or grouped expression begun above.
            )
        # Also require identical c432 fault identities before using its coverage denominator.
        if name == "c432" and set(validation["fault_ids"]) != universe:
            # Reject a changed universe even if the source benchmark bytes did not change.
            raise ValueError("The validated c432 fault universe differs from the pilot universe.")
    # Fix the candidate count for the first reproducible experiment.
    count = 1000
    # Use a different seed from the independent simulator-validation sample.
    seed = 20261109
    # Isolate candidate randomness from plotting and baseline ordering randomness.
    rng = random.Random(seed)
    # Sample unfiltered binary patterns; duplicates would remain separate candidates.
    patterns = [tuple(rng.randrange(2) for _ in circuit.inputs) for _ in range(count)]
    # Create the ignored directory for regenerable bulk records.
    processed = root / "data/processed"
    # Ensure a fresh checkout has the destination directory.
    processed.mkdir(parents=True, exist_ok=True)
    # Keep all labeled rows in input order for serialization and analysis.
    rows = []
    # Record full fault sets separately for efficient coverage comparisons.
    detections = []
    # Start timing the complete labeling loop, including detection-set conversion.
    labeling_start = perf_counter()
    # Evaluate each candidate without filtering on its inputs or detection count.
    for pattern_id, bits in enumerate(patterns):
        # Time the actual fault-simulation work for this candidate.
        start = perf_counter()
        # Compute the full set of detected faults, including previously detected ones.
        detected = {fault.id for fault in detect_faults(circuit, bits)}
        # Measure elapsed simulation time without including later serialization.
        elapsed = perf_counter() - start
        # Retain this full set for subsequent ordering diagnostics.
        detections.append(detected)
        # Save the input vector, complete label, count, and measured runtime.
        rows.append(
            # Begin a dictionary that associates field names with their values.
            {
                # Set the 'pattern_id' field to the corresponding value or calculation.
                "pattern_id": pattern_id,
                # Set the 'inputs' field to the corresponding value or calculation.
                "inputs": "".join(map(str, bits)),
                # Keep the complete detection set or its explicitly named summary.
                "detected_faults": sorted(detected),
                # Set the 'detection_count' field to the corresponding value or calculation.
                "detection_count": len(detected),
                # Record this candidate's measured fault-simulation time in seconds.
                "simulation_seconds": elapsed,
            # Finish the named collection of fields begun above.
            }
        # Close the function arguments or grouped expression begun above.
        )
        # Report progress at useful intervals during the longer pilot calculation.
        if (pattern_id + 1) % 100 == 0:
            # Flush output so a cloud caller can observe progress immediately.
            print(f"Labeled {pattern_id + 1}/{count} candidates.", flush=True)
    # Stop the labeling timer before generating orderings or figures.
    labeling_seconds = perf_counter() - labeling_start
    # Choose a stable filename for the complete regenerable candidate dataset.
    dataset = processed / "c432_pilot.jsonl"
    # Store one complete record per line, preserving even empty detection sets.
    dataset.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    # Hash only deterministic labels and inputs, excluding inherently variable timings.
    label_bytes = json.dumps(
        # Supply the next value or argument in the operation begun above.
        [{key: value for key, value in row.items() if key != "simulation_seconds"} for row in rows],
        # Store sort keys for use in the following steps.
        sort_keys=True,
    # Supply the next value or argument in the operation begun above.
    ).encode()
    # Start timing the informed ordering that sorts by total detection count.
    ranking_start = perf_counter()
    # Break equal-count ties by original candidate index for reproducibility.
    by_count = sorted(range(count), key=lambda index: (-len(detections[index]), index))
    # Record the count-ordering overhead separately from fault simulation.
    count_order_seconds = perf_counter() - ranking_start
    # Time the more expensive informed greedy ordering separately.
    ranking_start = perf_counter()
    # Select the candidate adding the most uncovered faults at each position.
    greedy = greedy_order(detections)
    # Save the measured cost of constructing the greedy reference.
    greedy_order_seconds = perf_counter() - ranking_start
    # Use 30 fixed random-order seeds on the same unchanged candidate pool.
    random_seeds = list(range(30))
    # Collect one unique-coverage curve for each random ordering.
    random_curves = []
    # Generate each baseline ordering independently from candidate generation.
    for ordering_seed in random_seeds:
        # Begin with every candidate index exactly once.
        order = list(range(count))
        # Shuffle with a dedicated reproducible random generator.
        random.Random(ordering_seed).shuffle(order)
        # Count unique detections across successive prefixes of this ordering.
        random_curves.append(cumulative_coverage(detections, order))
    # Convert the replicate curves to a numeric array for pointwise summaries.
    random_array = np.array(random_curves)
    # Compute the informed total-detection-count reference curve.
    count_curve = cumulative_coverage(detections, by_count)
    # Compute the informed greedy-new-coverage reference curve.
    greedy_curve = cumulative_coverage(detections, greedy)
    # Use the full fault universe as the denominator, including undetected faults.
    denominator = len(universe)
    # Create one figure for both full-range and early-budget views.
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    # Include the zero-pattern point on the horizontal axis.
    x = np.arange(count + 1)
    # Draw the same curves in both views so the early comparison remains consistent.
    for axis, limit in zip(axes, (count, 100), strict=True):
        # Shade the observed minimum-to-maximum range across random-order replicates.
        axis.fill_between(
            # Supply the next value or argument in the operation begun above.
            x,
            # Supply the next value or argument in the operation begun above.
            random_array.min(axis=0) / denominator * 100,
            # Supply the next value or argument in the operation begun above.
            random_array.max(axis=0) / denominator * 100,
            # Store alpha for use in the following steps.
            alpha=0.18,
            # Store color for use in the following steps.
            color="#64748b",
            # Store label for use in the following steps.
            label="Random min–max (30 orders)",
        # Close the function arguments or grouped expression begun above.
        )
        # Plot the average random ordering as the primary uninformed baseline.
        axis.plot(
            # Supply the next value or argument in the operation begun above.
            x, random_array.mean(axis=0) / denominator * 100, color="#64748b", label="Random mean"
        # Close the function arguments or grouped expression begun above.
        )
        # Label the count ordering explicitly as requiring post-simulation information.
        axis.plot(
            # Supply the next value or argument in the operation begun above.
            x,
            # Supply the next value or argument in the operation begun above.
            np.array(count_curve) / denominator * 100,
            # Store color for use in the following steps.
            color="#2563eb",
            # Store label for use in the following steps.
            label="Known detection count (informed)",
        # Close the function arguments or grouped expression begun above.
        )
        # Label greedy selection as an informed diagnostic rather than an ML result.
        axis.plot(
            # Supply the next value or argument in the operation begun above.
            x,
            # Supply the next value or argument in the operation begun above.
            np.array(greedy_curve) / denominator * 100,
            # Store color for use in the following steps.
            color="#d97706",
            # Store label for use in the following steps.
            label="Greedy new coverage (informed)",
        # Close the function arguments or grouped expression begun above.
        )
        # Show either the whole pool or the first 100 pattern evaluations.
        axis.set_xlim(0, limit)
        # Use a fixed percentage scale to keep panels directly comparable.
        axis.set_ylim(0, 100)
        # Describe the evaluation budget represented by each prefix.
        axis.set_xlabel("Patterns simulated")
        # State that repeated detections count only once.
        axis.set_ylabel("Unique fault coverage (%)")
        # Use light grid lines to help readers compare coverage budgets.
        axis.grid(alpha=0.2)
    # Explain the figure's scope and the absence of an ML result.
    figure.suptitle("c432 pilot · 1,000 seeded candidates · 864 faults · no ML model")
    # Place one legend in the full-range panel to avoid repeated text.
    axes[0].legend(loc="lower right", fontsize=8)
    # Save a shareable figure alongside the small result summaries.
    figure.savefig(root / "results/c432_pilot_coverage.png", dpi=180)
    # Release figure resources for future notebook or script runs.
    plt.close(figure)
    # Select a few useful budgets for the compact report.
    budgets = (1, 10, 25, 50, 100, 250, 500, 1000)
    # Summarize each ordering without claiming future ML will achieve these results.
    coverage = {
        # Supply the next value or argument in the operation begun above.
        str(budget): {
            # Set the 'random_mean' field to the corresponding value or calculation.
            "random_mean": float(random_array[:, budget].mean()),
            # Set the 'random_min' field to the corresponding value or calculation.
            "random_min": int(random_array[:, budget].min()),
            # Set the 'random_max' field to the corresponding value or calculation.
            "random_max": int(random_array[:, budget].max()),
            # Set the 'known_count' field to the corresponding value or calculation.
            "known_count": count_curve[budget],
            # Set the 'greedy' field to the corresponding value or calculation.
            "greedy": greedy_curve[budget],
        # Finish the named collection of fields begun above.
        }
        # Generate one item for each value in this sequence.
        for budget in budgets
    # Finish the named collection of fields begun above.
    }
    # Record provenance, complete-pool statistics, measured costs, and diagnostic coverage.
    summary = {
        # Set the 'circuit' field to the corresponding value or calculation.
        "circuit": "c432",
        # Set the 'candidate_count' field to the corresponding value or calculation.
        "candidate_count": count,
        # Set the 'candidate_seed' field to the corresponding value or calculation.
        "candidate_seed": seed,
        # Set the 'generator' field to the corresponding value or calculation.
        "generator": "Python random.Random(seed).randrange(2), input declaration order",
        # Set the 'fault_model' field to the corresponding value or calculation.
        "fault_model": "docs/fault-model.md version 1",
        # Identify the default algorithm used to generate this run's complete detection sets.
        "fault_simulator": "deductive fault-list propagation",
        # Record the full modeled fault count used as the coverage denominator.
        "fault_count": denominator,
        # Set the 'unique_patterns' field to the corresponding value or calculation.
        "unique_patterns": len(set(patterns)),
        # Set the 'zero_detection_patterns' field to the corresponding value or calculation.
        "zero_detection_patterns": sum(not item for item in detections),
        # Keep the complete detection set or its explicitly named summary.
        "detected_faults": count_curve[-1],
        # Set the 'undetected_faults' field to the corresponding value or calculation.
        "undetected_faults": denominator - count_curve[-1],
        # Set the 'coverage_percent' field to the corresponding value or calculation.
        "coverage_percent": 100 * count_curve[-1] / denominator,
        # Record source-file fingerprints so stale validation evidence can be detected.
        "source_sha256": source_hashes(root),
        # Set the 'netlist_sha256' field to the corresponding value or calculation.
        "netlist_sha256": validation["netlist_sha256"],
        # Set the 'labels_sha256_excluding_timing' field to the corresponding value or calculation.
        "labels_sha256_excluding_timing": hashlib.sha256(label_bytes).hexdigest(),
        # Set the 'labeling_seconds' field to the corresponding value or calculation.
        "labeling_seconds": labeling_seconds,
        # Set the 'count_order_seconds' field to the corresponding value or calculation.
        "count_order_seconds": count_order_seconds,
        # Set the 'greedy_order_seconds' field to the corresponding value or calculation.
        "greedy_order_seconds": greedy_order_seconds,
        # Set the 'random_order_seeds' field to the corresponding value or calculation.
        "random_order_seeds": random_seeds,
        # Set the 'coverage_counts_at_budget' field to the corresponding value or calculation.
        "coverage_counts_at_budget": coverage,
        # Set the 'limitations' field to the corresponding value or calculation.
        "limitations": "One candidate pool; informed references use complete fault labels. No ML, rare-fault labels, feature costs, or speedup claim.",
    # Finish the named collection of fields begun above.
    }
    # Save the small report in Git while leaving the larger dataset regenerable.
    (root / "results/c432_pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Save the full fault universe and provenance next to the ignored dataset too.
    (processed / "c432_pilot_metadata.json").write_text(
        # Supply the next value or argument in the operation begun above.
        json.dumps({**summary, "fault_ids": sorted(universe)}, indent=2) + "\n"
    # Close the function arguments or grouped expression begun above.
    )
    # Print the main result without hiding the undetected portion of the universe.
    print(
        # Supply this readable text, inserting calculated values where braces appear.
        f"Pilot complete: {count_curve[-1]}/{denominator} unique faults detected; "
        # Supply this readable text, inserting calculated values where braces appear.
        f"labeling took {labeling_seconds:.2f} seconds."
    # Close the function arguments or grouped expression begun above.
    )


# Execute the experiment only when this module is run directly.
if __name__ == "__main__":
    # Start labeling and baseline evaluation after validation evidence is checked.
    main()
