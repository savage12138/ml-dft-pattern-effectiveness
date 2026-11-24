"""Build independent per-circuit empirical rarity maps from uniform reference patterns."""

import csv
from collections import Counter
from math import floor, sqrt
from pathlib import Path
from statistics import NormalDist
from time import perf_counter

import run_cross_circuit as cross
import run_ranking_experiment as ranking

from dft_effectiveness import detect_faults
from dft_effectiveness.ranking import generate_patterns, require_disjoint

# Resolve data and outputs in the same checkout as the validated simulator.
ROOT = Path(__file__).resolve().parents[1]
# Share one fixed reference design with the rare-label training and evaluation script.
PROTOCOL = "configs/rare_fault_v1.json"
# Keep full reference observations and replay traces outside Git.
BULK = ROOT / "data/processed/rare_fault_v1"


# Load the four development circuit roles before any benchmark access.
def design():
    # Load the fixed thresholds, seeds and classifier settings.
    rules = ranking.read_json(ROOT / PROTOCOL)
    # Use exactly the candidate populations of the existing held-family experiment.
    prior = ranking.read_json(ROOT / rules["baseline"])
    # Check the complete historical source list before trusting saved evidence.
    for path, expected in prior["source_sha256"].items():
        # Stop if the simulation semantics, netlists or original selection code changed.
        if ranking.file_hash(ROOT / path) != expected:
            # Name the source of any inconsistency.
            raise ValueError(f"Baseline dependency changed: {path}")
    # Extract the fixed training and evaluation assignments.
    spec = prior["protocol"]
    # Refuse unexpected family assignments before opening any raw netlist.
    if spec["families"] != [["c432"], ["c880"], ["c499", "c1355"]] or spec["reserved_final"] != "c1908":
        # Preserve the shared c499/c1355 boundary and final-test seal.
        raise ValueError("Unexpected development families or reserved final circuit")
    # Reject extra or missing reference seeds, including any reference for the sealed circuit.
    if set(rules["reference_seeds"]) != {name for family in spec["families"] for name in family}:
        # A reference circuit must belong to one of the three development families.
        raise ValueError("Reference circuit membership mismatch")
    # Return only the checked design and source evidence.
    return rules, prior, spec


# Calculate a Wilson score interval for a fault's uniform-input detection probability.
def wilson(count, size):
    # Use a two-sided 95 percent marginal interval for each single fault.
    z = NormalDist().inv_cdf(0.975)
    # Estimate the probability directly from this circuit's reference frequency.
    p = count / size
    # Use the Wilson denominator and center, which remain defined at zero observations.
    scale = 1 + z**2 / size
    # Center the interval using the binomial score adjustment.
    center = (p + z**2 / (2 * size)) / scale
    # Compute the half-width from the sample size and estimated variance.
    half = z * sqrt(p * (1 - p) / size + z**2 / (4 * size**2)) / scale
    # Report exact endpoint bounds for the two extreme counts.
    return (0.0 if count == 0 else center - half, 1.0 if count == size else center + half)


# Select only observed faults at or below the specified inclusive frequency limit.
def rare_set(counts, size, percent):
    # Round the maximum allowed number of observations downward.
    cutoff = floor(size * percent / 100)
    # Exclude reference-unobserved faults from every empirical rare set.
    return {fault for fault, count in counts.items() if 1 <= count <= cutoff}


# Generate all reference pools after reserving every protected candidate and validation vector.
def main():
    # Load frozen rules and validated candidate-generation metadata.
    rules, _, spec = design()
    # Include both independently checked vectors and all benchmark candidate pools in the exclusion set.
    occupied = set()
    # Retain validated circuit objects without exposing any evaluation labels.
    circuits = {}
    # Visit only circuit names admitted by the membership guard.
    for name in rules["reference_seeds"]:
        # Validate the netlist and fault universe against independent reference evidence.
        circuit, universe, checked = cross.checked_circuit(name, spec)
        # Retain the modeled denominator, including faults never detected by the references.
        circuits[name] = circuit, sorted(universe)
        # Protect the independent Icarus vectors from use as rarity references.
        occupied.update(checked)
        # Protect both candidate partitions used in the paired cross-circuit experiment.
        for seeds in (spec["training_seeds"], spec["evaluation_seeds"]):
            # Compare full input bits across all same-width circuits, including the paired family.
            occupied.update(generate_patterns(len(circuit.inputs), spec["pool_size"], seeds[name]))
    # Also exclude the original c432 holdout and five later replication pools.
    for seed in range(20261124, 20261130):
        # These historical c432 holdouts used the same 36-bit unbiased generator.
        occupied.update(generate_patterns(len(circuits["c432"][0].inputs), 1000, seed))
    # Store compact manifests and counts separately from individual reference observations.
    summary = {}
    # Use all 4,096 prespecified vectors per new reference population.
    size = rules["reference_count"]
    # Freeze maps separately because fault identifiers and denominators are circuit-local.
    for name, (circuit, faults) in circuits.items():
        # Sample independent uniform inputs in primary-input declaration order.
        patterns = generate_patterns(len(circuit.inputs), size, rules["reference_seeds"][name])
        # Fail on overlap rather than choosing seeds or discarding observations after inspection.
        require_disjoint(occupied, patterns)
        # Keep subsequent reference populations disjoint as well.
        occupied.update(patterns)
        # Use the sorted universe as a stable dictionary for compact detection masks.
        indices = {fault: i for i, fault in enumerate(faults)}
        # Initialize every fault at zero, including those the sample never observes.
        counts = dict.fromkeys(faults, 0)
        # Keep individual reference sets auditable using hex-encoded binary masks.
        masks = []
        # Measure the evaluator's reference acquisition and tallying cost separately from online ranking.
        start = perf_counter()
        # Every simulated reference candidate contributes once to the estimated rates.
        for bits in patterns:
            # Simulate a full detection set without cross-pattern dropping.
            detected = detect_faults(circuit, bits)
            # Store all observations so frequency verification can be independent of the tally.
            mask = 0
            # Increment at most once per single fault and reference pattern.
            for fault in detected:
                # Look up the portable stem/branch identifier.
                key = fault.id
                # Tally a Bernoulli success for this fault.
                counts[key] += 1
                # Mark the corresponding bit for later reconstruction.
                mask |= 1 << indices[key]
            # Use hexadecimal to compactly serialize the potentially wide fault mask.
            masks.append(format(mask, "x"))
        # End the offline timer before file I/O or interval calculations.
        seconds = perf_counter() - start
        # Persist exact input identities and the fault-bit dictionary beside each observation.
        ids = ranking.identities(patterns)
        # Create an isolated evidence directory for this circuit.
        folder = BULK / name
        # Regenerate the directory in a fresh checkout.
        folder.mkdir(parents=True, exist_ok=True)
        # Pair reference rows to masks in unchanged candidate order.
        ranking.save_json(folder / "reference.json", {"candidates": ids, "fault_ids": faults, "masks_hex": masks})
        # Write frequencies and Wilson intervals for every modeled fault, including zeros.
        with (folder / "frequencies.csv").open("w", newline="") as stream:
            # Use explicit portable newlines for repeatable file digests.
            writer = csv.writer(stream, lineterminator="\n")
            # Name each probability and uncertainty field.
            writer.writerow(["fault", "detections", "reference_size", "rate", "wilson95_low", "wilson95_high"])
            # Preserve stable fault identity and denominator for each row.
            for fault, count in counts.items():
                # Write the empirical detection rate and its marginal interval.
                writer.writerow([fault, count, size, count / size, *wilson(count, size)])
        # Create evaluator-only maps for the primary and prespecified sensitivity cutoffs.
        levels = [rules["primary_percent"], *rules["sensitivity_percent"]]
        # Version actual rare fault identities for independent audit.
        maps = {str(p): sorted(rare_set(counts, size, p)) for p in levels}
        # Bind the per-fault rates and per-pattern masks to the small published result.
        hashes = {p: ranking.file_hash(folder / p) for p in ("reference.json", "frequencies.csv")}
        # Save the full frequency distribution compactly as count -> number of faults.
        histogram = dict(sorted(Counter(counts.values()).items()))
        # Expose reference-unobserved identities separately from rare labels.
        zeros = [fault for fault in faults if counts[fault] == 0]
        # Keep the exact seed and input fingerprint for later checks.
        summary[name] = {"reference_size": size, "seed": rules["reference_seeds"][name], "fault_count": len(faults),
                         # Include frozen identities and counts for all three definitions.
                         "rare": maps, "unobserved": zeros, "histogram": histogram, "inputs_sha256": ranking.digest(ids),
                         # Bind raw evidence and keep offline reference cost out of online deployment timings.
                         "bulk_sha256": hashes, "reference_seconds": seconds}
        # Report completed reference labeling without exposing any evaluation-candidate labels.
        print(f"Froze {name}: {len(maps[str(rules['primary_percent'])])} rare, {len(zeros)} unobserved.", flush=True)
    # Fingerprint the exact new rules, reference builder and historical provenance.
    sources = {p: ranking.file_hash(ROOT / p) for p in (PROTOCOL, rules["baseline"], "scripts/build_rare_reference.py")}
    # Publish the reference maps before any classifier training or candidate scoring.
    ranking.save_json(ROOT / "results/rare_reference_summary.json", {"source_sha256": sources, "circuits": summary})


# Run reference acquisition independently of model fitting and ranking evaluation.
if __name__ == "__main__":
    # Build the four separate reference maps.
    main()
