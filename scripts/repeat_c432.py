"""Apply the published c432 models to five fresh pools and replay their frozen orders."""

import hashlib
import json
import platform
from bisect import bisect_left
from math import ceil
from pathlib import Path

import numpy as np
import run_ranking_experiment as original
import sklearn
from threadpoolctl import threadpool_limits

from dft_effectiveness import fault_universe, read_bench
from dft_effectiveness.coverage import cumulative_coverage
from dft_effectiveness.ranking import (
    SPEModel,
    extract_matrix,
    generate_patterns,
    make_model,
    require_disjoint,
)

# Keep the five candidate-generator seeds independent of the thirty permutation seeds.
POOL_SEEDS = (20261125, 20261126, 20261127, 20261128, 20261129)
# Use the verified baseline report for the selected settings and data fingerprints.
BASELINE = "results/c432_ranking_summary.json"
# Preserve the predeclared small-budget comparison.
BUDGET = 50
# Count the first prefix reaching this percentage of all modeled faults.
TARGET = 98


# Reconstruct the four original deployment fits without repeating model selection.
def restore_models(circuit, universe, baseline):
    # Reuse the same distribution, random states, and healthy-feature schema.
    config = baseline["protocol"]
    # Recover every original development input in generation order.
    dev = generate_patterns(len(circuit.inputs), config["development_count"], config["development_seed"])
    # Compute the same whitelisted matrix without accessing any new-pool outcomes.
    matrix, _ = extract_matrix(circuit, dev)
    # Check the independently generated feature identities against the full labels.
    ids = original.identities(dev)
    # Regenerate the original targets so the replication works in a clean checkout.
    labels = original.label_pool(circuit, dev, universe)
    # Match actual row IDs and bit strings before joining counts to features.
    original.check_alignment(ids, labels)
    # Use the published byte-level evidence for both training inputs and targets.
    fingerprints = baseline["fingerprints"]
    # Reject any change to a development feature, candidate, or label.
    if original.matrix_hash(ids, matrix) != fingerprints["development_feature_csv"] or original.digest(labels) != fingerprints["development_labels"]:
        # A different training dataset would give a different replication.
        raise ValueError("The development matrix or full labels differ from the published fit.")
    # Keep the original training row order when extracting numeric targets.
    counts = np.array([row["detection_count"] for row in labels])
    # Fit each chosen estimator just once, outside the five-pool loop.
    models = {}
    # Read the original winners without running a validation search.
    for method, params in baseline["selection"]["selected"].items():
        # Use the exact pipeline and seed that produced the published scores.
        models[method] = make_model(method, params, config["model_seed"]).fit(matrix, counts)
    # Reconstruct the novelty model using healthy development features alone.
    models["spe"] = SPEModel(config["spe_variance"]).fit(matrix)
    # Recreate the previous holdout only to verify the fitted scoring functions.
    prior = generate_patterns(len(circuit.inputs), config["test_count"], config["test_seed"])
    # Regenerate the original scores, tie priorities and all random permutations without labels.
    snapshot = original.freeze_orders(circuit, prior, models, config)
    # Include input identities exactly as the baseline serializer did.
    snapshot["candidates"] = original.identities(prior)
    # Match the original snapshot bytes, including every floating-point score and permutation.
    snapshot_bytes = (json.dumps(snapshot, indent=2, allow_nan=False) + "\n").encode()
    # Require the actual restored scores to match before opening the replication.
    if hashlib.sha256(snapshot_bytes).hexdigest() != baseline["bulk_sha256"]["frozen.json"]:
        # Report changes in numerical environment or fitted state explicitly.
        raise ValueError("Restored scores or orders differ from the published original snapshot.")
    # Exclude both original datasets from every new pool.
    return models, set(dev).union(prior)


# Return the first number of patterns needed to reach a full-universe threshold.
def first_hit(curve, minimum):
    # Search the nondecreasing curve, whose element zero represents the empty prefix.
    index = bisect_left(curve, minimum)
    # Use JSON null when even the complete pool misses the threshold.
    return index if index < len(curve) else None


# Measure one frozen pool and keep the complete evidence needed to audit its timings.
def measure_pool(folder, circuit, patterns, models, universe, config):
    # Read the actual on-disk freeze written before any replication labels were computed.
    frozen = original.read_json(folder / "frozen.json")
    # Obtain full evaluation labels including faults previously found by other patterns.
    labels = original.label_pool(circuit, patterns, universe)
    # Match evaluation rows to both their frozen candidate IDs and bit strings.
    original.check_alignment(frozen["candidates"], labels)
    # Repeat feature work, ordering, and full-set-checked simulation in rotating order.
    runs = original.replay(circuit, patterns, labels, models, frozen, config)
    # Provide the complete detection set for each original input row.
    sets = [row["detected_faults"] for row in labels]
    # Include undetected faults in the denominator when rounding up to a whole fault.
    minimum = ceil(TARGET * len(universe) / 100)
    # Keep every random order's own coverage and first crossing for comparisons.
    shuffles = {}
    # Evaluate all thirty frozen permutations against identical pattern labels.
    for seed, order in frozen["random_orders"].items():
        # Accumulate distinct faults through every prefix of this exact permutation.
        curve = cumulative_coverage(sets, order)
        # Save both prespecified outcomes in permutation-seed order.
        shuffles[seed] = {"faults_at_50": curve[BUDGET], "patterns_to_98": first_hit(curve, minimum)}
    # Keep real timings paired to the four learned permutations and seed zero only.
    methods = {}
    # Each entry corresponds to a fully replayed order.
    for name, order in frozen["orders"].items():
        # Count the actual union of faults found by each successive prefix.
        curve = cumulative_coverage(sets, order)
        # Pair the first target crossing with its own three measured prefix times.
        target = original.target_cost(curve, runs, name, len(universe), TARGET)
        # Preserve individual timings as well as the median for the published table.
        methods[name] = {"faults_at_50": curve[BUDGET], "at_98_percent": target}
    # Preserve complete ground truth and raw timings so every table entry can be reconstructed.
    original.save_json(folder / "evaluation.json", {"labels": labels, "replays": runs})
    # Bind the measurements to the inputs, scores, frozen orders and raw evidence.
    hashes = {name: original.file_hash(folder / name) for name in ("frozen.json", "evaluation.json")}
    # Keep full-pool coverage explicit in case a future pool misses the target.
    return {"unique_inputs": len(set(patterns)), "total_detected": curve[-1], "methods": methods,
            # Include every random outcome and identify the bulk records used for verification.
            "random_by_seed": shuffles, "bulk_sha256": hashes}


# Run the complete fixed-model replication from verified source files.
def main():
    # Resolve paths relative to the checkout containing the replication script.
    root = Path(__file__).resolve().parents[1]
    # Start from the versioned experiment, including its exact hyperparameters.
    baseline = original.read_json(root / BASELINE)
    # Match every baseline implementation, netlist and prior validation report to the recorded bytes.
    for name, expected in baseline["source_sha256"].items():
        # Abort if the fixed pipeline or its supporting evidence has changed.
        if original.file_hash(root / name) != expected:
            # Identify the stale dependency before running any detector.
            raise ValueError(f"Baseline source mismatch: {name}")
    # Read the original c432 circuit from its verified BENCH file.
    circuit = read_bench(root / "data/raw/c432.bench")
    # Include every validated stuck-at stem and branch fault.
    universe = {fault.id for fault in fault_universe(circuit)}
    # Require passing independent reference checks on the actual simulator and circuit.
    original.verify_sources(root, universe)
    # Verify the recovered model scores before scoring any new pattern.
    models, seen = restore_models(circuit, universe, baseline)
    # Inherit count, tie priority, random seeds, and timing rules from the original protocol.
    config = baseline["protocol"]
    # Place reproducible bulk evidence in the project's ignored data directory.
    bulk = root / "data/processed/c432_five_pools"
    # Retain every generated row in candidate order for the later independent labeling step.
    pools = {}
    # Complete all five freezes before requesting the first new label.
    for seed in POOL_SEEDS:
        # Generate unfiltered random inputs, preserving duplicates within any pool.
        patterns = generate_patterns(len(circuit.inputs), config["test_count"], seed)
        # Fail on overlaps with development, the previous holdout, or any earlier new pool.
        require_disjoint(seen, patterns)
        # Track every complete bit vector across populations.
        seen.update(patterns)
        # Keep original row positions even when input vectors are repeated.
        pools[seed] = patterns
        # Compute the four score vectors and all random orders without using labels.
        frozen = original.freeze_orders(circuit, patterns, models, config)
        # Attach identities to verify subsequent label joins independently.
        frozen["candidates"] = original.identities(patterns)
        # Isolate each pool's evidence under its generator seed.
        folder = bulk / str(seed)
        # Create the directory on first execution.
        folder.mkdir(parents=True, exist_ok=True)
        # Save scores and permutations before evaluation.
        original.save_json(folder / "frozen.json", frozen)
    # Record the evidence for the fixed model reconstruction and run environment.
    summary = {
        # Point to the baseline settings and its verified snapshot.
        "baseline_sha256": original.file_hash(root / BASELINE),
        # Identify the exact code used to generate this replication.
        "driver_sha256": original.file_hash(Path(__file__)),
        # Record the original score snapshot matched by the reconstructed models.
        "original_freeze_sha256": baseline["bulk_sha256"]["frozen.json"],
        # Record numerical versions and hardware for interpreting local timing.
        "environment": [platform.platform(), platform.python_version(), np.__version__, sklearn.__version__],
        # Preserve the common full-universe denominator.
        "fault_count": len(universe),
        # Record the number of unfiltered rows per candidate-generator seed.
        "pool_size": config["test_count"],
        # Preserve the previously declared pool seeds and their execution order.
        "pool_seeds": list(POOL_SEEDS),
        # Use precisely the online component boundaries of the original experiment.
        "timing_scope": baseline["online_scope"],
        # Store one independent set of measurements per fresh pool.
        "pools": {},
        # End the common metadata before beginning any new fault labeling.
    }
    # Use the already fitted estimators for every pool and replay.
    for seed, patterns in pools.items():
        # Store the measured outcomes alongside their regenerable evidence hashes.
        summary["pools"][seed] = measure_pool(bulk / str(seed), circuit, patterns, models, universe, config)
        # Emit progress only after every replay for this pool has passed its full-set checks.
        print(f"Verified pool {seed} ({len(patterns)} candidates).", flush=True)
    # Publish the compact results only after all five evaluations succeed.
    original.save_json(root / "results/c432_five_pools.json", summary)


# Limit supported numerical thread pools exactly as in the original deployment fit.
if __name__ == "__main__":
    # Keep the same threading scope for numerical fitting, scoring and replay.
    with threadpool_limits(limits=1):
        # Run all five pools as one frozen-model experiment.
        main()
