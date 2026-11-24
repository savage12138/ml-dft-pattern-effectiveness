"""Reproduce the fixed c432 development, frozen holdout, and timing experiment."""

import csv
import hashlib
import io
import json
import math
import os
import platform
import random
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits
from validate_faults import source_hashes

from dft_effectiveness import detect_faults, fault_universe, read_bench
from dft_effectiveness.coverage import cumulative_coverage
from dft_effectiveness.features import FEATURE_NAMES
from dft_effectiveness.ranking import (
    SPEModel,
    extract_matrix,
    generate_patterns,
    make_model,
    ranked_order,
    require_disjoint,
    select_parameters,
    split_development,
)

# Locate both the protocol and its outputs relative to this script.
ROOT = Path(__file__).resolve().parents[1]
# Use the same fixed protocol for the command line and the notebook.
CONFIG = "configs/c432_ranking_v1.json"


# Read a saved JSON object without relying on dictionary insertion order.
def read_json(path):
    # Decode the entire small document.
    return json.loads(path.read_text())


# Hash a file's exact bytes, including line endings.
def file_hash(path):
    # Use the same SHA-256 algorithm as the original pilot.
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Match the pilot's canonical encoding of ordered records.
def digest(records):
    # Sort object keys while preserving array order and repeated rows.
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


# Fail closed if an independent comparison used different sources or reported an error.
def check_report(report, netlist_hash, sources):
    # Check the original benchmark, the simulator, and both reference comparisons.
    if report["netlist_sha256"] != netlist_hash or report["source_sha256"] != sources:
        # Stop before producing labels under different semantics.
        raise ValueError("Stale independent validation report: source or netlist hash changed.")
    # Inspect both engines as well as their combined result.
    if any(report[key] for key in ("mismatch_count", "serial_mismatch_count", "deductive_mismatch_count")):
        # Require successful validation of the current implementation.
        raise ValueError("Independent fault validation reported a mismatch.")


# Verify evidence for both circuits and the independent all-gates fixture.
def verify_sources(root, universe):
    # Recompute the simulator and reference implementation hashes from this checkout.
    sources = source_hashes(root)
    # Verify every raw file against the original checksum manifest.
    for line in (root / "data/raw/SHA256SUMS").read_text().splitlines():
        # Separate the expected digest from the repository-relative filename.
        expected, name = line.split()
        # Reject raw bytes that differ from the original benchmark.
        if file_hash(root / name) != expected:
            # Identify which acquisition is inconsistent.
            raise ValueError(f"BENCH checksum mismatch: {name}")
    # Read all three independent checks before generating candidates.
    for name in ("c17", "gates_and_branches", "c432"):
        # Locate the synthetic circuit separately from the two original benchmarks.
        folder = "tests/fixtures" if name == "gates_and_branches" else "data/raw"
        # Open the independently generated evidence for this circuit.
        report = read_json(root / f"results/{name}_fault_validation.json")
        # Bind the evidence to the exact source and benchmark bytes.
        check_report(report, file_hash(root / folder / f"{name}.bench"), sources)
        # Require all validated c432 sites even when a candidate pool misses some.
        if name == "c432" and (set(report["fault_ids"]) != universe or len(universe) != 864):
            # Do not silently reinterpret the fixed coverage denominator.
            raise ValueError("The live fault universe differs from the validated 864 faults.")
    # Load the earlier labels and feature contracts without reading bulk datasets.
    pilot = read_json(root / "results/c432_pilot_summary.json")
    # Reuse the saved source hashes and canonical CSV fingerprint from milestone 03.
    features = read_json(root / "results/c432_feature_summary.json")
    # Check the label report against the same simulator and original circuit.
    if pilot["source_sha256"] != sources or pilot["netlist_sha256"] != report["netlist_sha256"]:
        # Explain the incompatible label reference.
        raise ValueError("The pilot refers to different simulator or netlist bytes.")
    # Check the feature extractor, its dependencies, and the feature-generation script.
    for name, expected in features["source_sha256"].items():
        # Compare bytes directly before calculating a matrix.
        if file_hash(root / name) != expected:
            # Identify a changed feature definition or dependency.
            raise ValueError(f"Feature source mismatch: {name}")
    # Confirm both prior milestones describe the same input and feature schema.
    if features["netlist_sha256"] != pilot["netlist_sha256"] or list(FEATURE_NAMES) != features["feature_names"]:
        # Stop if historical feature rows use another circuit or column order.
        raise ValueError("The feature reference uses a different circuit or schema.")
    # Return the two references for the ordered development-row checks.
    return pilot, features


# Identify each candidate by row number and its complete input vector.
def identities(patterns):
    # Use strings to keep leading zeros intact in saved JSON and CSV.
    return [{"pattern_id": i, "inputs": "".join(map(str, bits))} for i, bits in enumerate(patterns)]


# Simulate every candidate from scratch and preserve its complete label.
def label_pool(circuit, patterns, universe):
    # Retain empty sets and multiple rows representing the same bits.
    rows = []
    # Visit patterns in generator order independently of how they will be ranked.
    for index, bits in enumerate(patterns):
        # Convert immutable simulator faults to their portable identifiers.
        faults = {fault.id for fault in detect_faults(circuit, bits)}
        # Prevent an unknown fault from increasing measured coverage.
        if not faults <= universe:
            # Reject the inconsistent label immediately.
            raise ValueError("A detected fault lies outside the validated universe.")
        # Use the exact four fields fingerprinted by the original pilot.
        rows.append({
            # Keep the generation index even when two candidates have identical bits.
            "pattern_id": index,
            # Preserve leading zeros in the complete input vector.
            "inputs": "".join(map(str, bits)),
            # Sort stable fault identifiers for portable label hashes.
            "detected_faults": sorted(faults),
            # Count each fault once for the supervised target.
            "detection_count": len(faults),
            # Finish this set of related report fields.
        })
    # Keep complete rows together for artifact writing and evaluation.
    return rows


# Rebuild the milestone-03 CSV in memory to check feature values and identities together.
def matrix_hash(ids, matrix):
    # Collect CSV text without modifying the original feature files.
    buffer = io.StringIO()
    # Specify the same line endings as the feature-generation script.
    writer = csv.writer(buffer, lineterminator="\n")
    # Place metadata before the explicit feature whitelist.
    writer.writerow(("pattern_id", "inputs", *FEATURE_NAMES))
    # Require exactly one row of numeric features per input identity.
    for row, values in zip(ids, matrix, strict=True):
        # Convert NumPy values to the native floats written by the original extractor.
        writer.writerow((row["pattern_id"], row["inputs"], *values.tolist()))
    # Hash the exact ordered CSV bytes.
    return hashlib.sha256(buffer.getvalue().encode()).hexdigest()


# Check the ordered identities before pairing a feature row with a label row.
def check_alignment(ids, labels):
    # Inspect both fields even if both datasets have the same row count.
    for row, label in zip(ids, labels, strict=True):
        # Compare the full bit string so a reordered or independently seeded pool cannot pass.
        if (row["pattern_id"], row["inputs"]) != (label["pattern_id"], label["inputs"]):
            # Abort the join instead of reassigning labels.
            raise ValueError("Feature and label candidate IDs or input bits disagree.")


# Select all settings on the development split, then refit fresh models on the full pool.
def fit_development(config, patterns, matrix, labels, fault_count):
    # Group duplicate bit strings independently of their labels.
    train, valid = split_development(patterns, config["validation_fraction"], config["split_seed"])
    # Recover complete distinct-fault sets for the validation objective.
    valid_sets = [labels[i]["detected_faults"] for i in valid]
    # Counts are the only supervised training target.
    counts = np.array([row["detection_count"] for row in labels])
    # Make training and validation rows explicit at the selection boundary.
    train_x, valid_x = matrix[train], matrix[valid]
    # Save settings and all trial metrics in declared grid order.
    selected, trials, tuning = {}, {}, {}
    # Evaluate the three supervised grids before fitting any final model.
    for name, grid in config["models"].items():
        # Include training, validation predictions, ranking, and objective evaluation.
        start = perf_counter()
        # Supply only the two development partitions to the selector.
        selected[name], trials[name] = select_parameters(
            # Pass the training rows and validation labels grouped by candidate.
            name, grid, train_x, counts[train], valid_x, valid_sets,
            # Reuse fixed budgets and seeds for every trial.
            config["validation_budgets"], fault_count, config["model_seed"], config["validation_tie_seed"],
        # End the call that returns the winner and its audit trail.
        )
        # Keep this elapsed time separate from post-selection refitting.
        tuning[name] = perf_counter() - start
    # Construct fresh estimators with no state from individual grid trials.
    models = {name: make_model(name, params, config["model_seed"]) for name, params in selected.items()}
    # Add the unsupervised model using its predeclared variance rule.
    models["spe"] = SPEModel(config["spe_variance"])
    # Save final fitting time for each method.
    fits = {}
    # Learn deployment transforms using every development row after selection.
    for name, model in models.items():
        # Start immediately before the fitting call.
        start = perf_counter()
        # Fit SPE without making any count labels available to it.
        if name == "spe":
            # Learn only the reference distribution of healthy features.
            model.fit(matrix)
        # The three regressors also learn from complete per-pattern counts.
        else:
            # Refit the selected pipeline, including all of its transforms.
            model.fit(matrix, counts)
        # Stop the offline timer before test candidates exist.
        fits[name] = perf_counter() - start
    # Count the actual dimensions retained by each final PCA fit.
    dimensions = {"spe": int(models["spe"].pca_.n_components_), "pca_ridge": int(models["pca_ridge"]["pca"].n_components_)}
    # Record indices separately from features so the split can be audited.
    split = {"training": train.tolist(), "validation": valid.tolist()}
    # Return the fitted estimators and evidence for the compact report.
    return models, split, {
        # Retain the winning settings for the three supervised methods.
        "selected": selected,
        # Keep all trial scores, errors, and fitting durations.
        "validation_trials": trials,
        # Report the actual component counts after the final fits.
        "pca_dimensions": dimensions,
        # Include predictions and validation scoring in the search cost.
        "tuning_seconds": tuning,
        # Separate final full-development fitting from selection.
        "refit_seconds": fits,
        # Finish this set of related report fields.
    }


# Shuffle candidate positions with a private generator for a reproducible random baseline.
def random_order(count, seed):
    # Start with every position exactly once.
    order = list(range(count))
    # Shuffle in place without reading features or labels.
    random.Random(seed).shuffle(order)
    # Return the complete permutation for this seed.
    return order


# Prepare a fresh all-pool matrix and score one learned ordering, measuring each phase.
def learned_order(circuit, patterns, name, model, seed):
    # Charge this method for its own topology, extraction, and matrix assembly.
    matrix, costs = extract_matrix(circuit, patterns)
    # Time only the prediction or reconstruction calculation here.
    start = perf_counter()
    # Apply fixed development transforms to untouched candidate features.
    scores = model.score_samples(matrix) if name == "spe" else model.predict(matrix)
    # Include transformations inside prediction in the online scoring cost.
    costs["scoring_seconds"] = perf_counter() - start
    # Time stable ordering separately from numerical prediction.
    start = perf_counter()
    # Shuffle ties independently of test labels and sort descending.
    order = ranked_order(scores, seed)
    # Record the cost before converting results for JSON.
    costs["ordering_seconds"] = perf_counter() - start
    # Keep the entire permutation and a score for each original candidate.
    return order, scores.tolist(), costs


# Freeze all permutations before the driver can generate any test labels.
def freeze_orders(circuit, patterns, models, config):
    # Preserve every random seed's full order for coverage evaluation.
    random_orders = {str(seed): random_order(len(patterns), seed) for seed in config["random_order_seeds"]}
    # Use precisely seed zero for the random timing comparison.
    orders = {"random": random_orders["0"]}
    # Store scores in original input order, independent of evaluation labels.
    scores = {}
    # Make one label-free ranking for each fitted method.
    for name, model in models.items():
        # Score all candidates using the same exact-tie priority.
        orders[name], scores[name], _ = learned_order(circuit, patterns, name, model, config["test_tie_seed"])
    # This snapshot contains only information available before fault simulation.
    return {"orders": orders, "random_orders": random_orders, "scores": scores}


# Measure simulation prefixes for one fixed ordering, checking full labels outside the timers.
def time_order(circuit, patterns, labels, order, costs):
    # Keep raw incremental measurements so any prefix can be reconstructed.
    durations = []
    # Begin with the all-pool work already charged to this method.
    online = [sum(costs.values())]
    # Simulate in ranked order, retaining previously detected faults on every call.
    for index in order:
        # Fetch the input vector before starting the detector timer.
        bits = patterns[index]
        # Start the local wall clock immediately before simulation.
        start = perf_counter()
        # Simulate the actual pattern even though its evaluation label is available.
        detected = detect_faults(circuit, bits)
        # Stop before ID conversion, equality checking, and prefix bookkeeping.
        seconds = perf_counter() - start
        # Compare complete sets, not just the number of detected faults.
        if {fault.id for fault in detected} != set(labels[index]["detected_faults"]):
            # Refuse to publish timings for an incorrect replay.
            raise ValueError(f"Replay detection set mismatch at candidate {index}.")
        # Retain raw per-pattern readings before reducing repetitions.
        durations.append(seconds)
        # Accumulate measured components from the first candidate to this prefix.
        online.append(online[-1] + seconds)
    # Keep phase costs, incremental simulation times, and full online curves.
    return {"components": costs, "simulation_seconds": durations, "online_seconds": online}


# Rotate execution order to reduce a fixed first/last-method timing bias.
def replay(circuit, patterns, labels, models, frozen, config):
    # Preserve the original method order before applying each rotation.
    names = list(frozen["orders"])
    # Store three independent records per method.
    runs = []
    # Repeat feature preparation, inference, ordering, and simulation on every replay.
    for repetition in range(config["timing_repetitions"]):
        # Insertion order records the actual sequence of methods for this replay.
        run = {}
        # Rotate by one position for each successive pass through the methods.
        for name in names[repetition:] + names[:repetition]:
            # Random ordering has no feature or inference cost.
            if name == "random":
                # Start the clock before constructing and shuffling the index list.
                start = perf_counter()
                # Regenerate the same baseline paired to the seed-zero coverage curve.
                order = random_order(len(patterns), 0)
                # Charge this method only for ordering before fault simulation.
                costs = {"ordering_seconds": perf_counter() - start}
            # Each learned method must pay to score the entire pool on every replay.
            else:
                # Repeat label-independent preprocessing and ranking from scratch.
                order, _, costs = learned_order(circuit, patterns, name, models[name], config["test_tie_seed"])
            # Verify the replay follows exactly the order frozen before labeling.
            if order != frozen["orders"][name]:
                # Mixing orders would invalidate the paired cost and coverage.
                raise ValueError(f"Replay permutation changed for {name}.")
            # Time all simulation prefixes and check every detected-fault set.
            run[name] = time_order(circuit, patterns, labels, order, costs)
        # Preserve this entire repetition before beginning the next rotation.
        runs.append(run)
    # Return raw readings with no confidence-interval interpretation.
    return runs


# Find the first prefix that detects enough distinct faults and pair its own timings.
def target_cost(curve, runs, name, fault_count, percent):
    # Round upward because only whole faults can be detected.
    required = math.ceil(fault_count * percent / 100)
    # An unreachable target has no pattern count or runtime.
    prefix = next((i for i, count in enumerate(curve) if count >= required), None)
    # Preserve missing targets explicitly as JSON null.
    if prefix is None:
        # Avoid inventing a time at the end of the pool.
        return None
    # Use the same prefix in each of this method's three ordered replays.
    times = [run[name]["online_seconds"][prefix] for run in runs]
    # Include raw values alongside their median.
    return {"patterns": prefix, "detected": curve[prefix], "seconds": times, "median_seconds": median(times)}


# Summarize only predeclared budgets and targets after all test orders are fixed.
def evaluate(frozen, labels, runs, budgets, fault_count):
    # Retrieve complete sets in original candidate order.
    detections = [row["detected_faults"] for row in labels]
    # Draw one distinct-coverage curve for each learned method and random seed zero.
    curves = {name: cumulative_coverage(detections, order) for name, order in frozen["orders"].items()}
    # Obtain all thirty random coverage curves, keeping seed identities.
    orders = frozen["random_orders"]
    # Associate each computed prefix curve with its actual shuffle seed.
    random_curves = {seed: cumulative_coverage(detections, order) for seed, order in orders.items()}
    # Summarize observed random variation at the fixed budgets.
    baseline = {}
    # Look up the distinct union size after each requested prefix.
    for budget in budgets:
        # Gather counts from permutations of the same pool.
        counts = [curve[budget] for curve in random_curves.values()]
        # Report the descriptive range, not a sampling interval.
        baseline[budget] = {"mean": mean(counts), "min": min(counts), "max": max(counts)}
    # Compare the actual seed-zero timing order to each fitted method.
    coverage = {name: {b: curve[b] for b in budgets} for name, curve in curves.items()}
    # Record whole-pattern costs to the three full-universe targets.
    targets = {}
    # Pair every target with its own ranking and timing prefix.
    for name, curve in curves.items():
        # Each key is the percent of all 864 faults, including undetected faults.
        targets[name] = {p: target_cost(curve, runs, name, fault_count, p) for p in (90, 95, 98)}
    # Calculate count diagnostics only for the supervised regressors.
    actual = np.array([len(row) for row in detections])
    # Keep diagnostics distinct from the coverage objective used in selection.
    diagnostics = {}
    # Evaluate each frozen supervised prediction vector in original row order.
    for name in ("ridge", "random_forest", "pca_ridge"):
        # Keep predicted values in their original units of faults per candidate.
        predicted = frozen["scores"][name]
        # Report errors in units of faults per pattern and explained variation.
        diagnostics[name] = {
            # Squaring errors before averaging gives larger misses more weight.
            "rmse": float(root_mean_squared_error(actual, predicted)),
            # Average absolute count errors in faults per pattern.
            "mae": float(mean_absolute_error(actual, predicted)),
            # Measure the reduction in squared error relative to a constant mean prediction.
            "r2": float(r2_score(actual, predicted)),
            # Finish this set of related report fields.
        }
    # Store the raw component totals for every repetition alongside the target results.
    components = {}
    # Summarize full runs without discarding their measured component values.
    for name in curves:
        # Keep raw times in repetition order so totals can be independently checked.
        components[name] = []
        # Each repetition has its own all-pool overhead and full simulation duration.
        for run in runs:
            # Sum only the detector calls, excluding replay verification.
            simulation = sum(run[name]["simulation_seconds"])
            # Combine that duration with the same repetition's preprocessing costs.
            components[name].append(run[name]["components"] | {"simulation_seconds": simulation})
    # Save compact metrics separately from bulky curves and prefix timings.
    compact = {
        # Report counts for every learned order and the timed random seed.
        "coverage_counts": coverage,
        # Preserve the descriptive range across all thirty shuffles.
        "random_coverage": baseline,
        # Pair each coverage target with its first attainable prefix.
        "targets_percent": targets,
        # Describe count accuracy only for methods trained to predict counts.
        "regression": diagnostics,
        # Retain individual repetitions for every measured component.
        "replay_seconds": components,
        # Finish this set of related report fields.
    }
    # Return both representations for reporting and independent audit.
    return compact, curves, random_curves


# Draw the coverage and component-accounted runtime figures from the same replay evidence.
def plot_results(folder, curves, random_curves, runs, fault_count):
    # Set a project-local font cache before importing plotting functions.
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    # Use a file-based backend on both the Mac and headless runners.
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    # Use consistent colors and descriptive legend labels in both figures.
    names = {
        # Record the random value for this experiment.
        "random": "Random",
        # Record the ridge value for this experiment.
        "ridge": "Ridge",
        # Record the random forest value for this experiment.
        "random_forest": "Random forest",
        # Record the pca ridge value for this experiment.
        "pca_ridge": "PCA + ridge",
        # Record the spe value for this experiment.
        "spe": "SPE",
        # Finish this set of related report fields.
    }
    # Omit the empty prefix because the prefix axis is logarithmic.
    budgets = np.arange(1, len(curves["random"]))
    # Make random variation visible without hiding the individual learned curves.
    samples = np.asarray(list(random_curves.values()))[:, 1:] * 100 / fault_count
    # Use a separate figure for each scientific quantity and unit.
    for kind in ("coverage", "runtime"):
        # Reserve room below each plot for an unobstructed legend.
        fig, ax = plt.subplots(figsize=(8.2, 5.2), layout="constrained")
        # Show the range over the thirty original random permutations.
        if kind == "coverage":
            # Use a neutral band for the descriptive minimum and maximum at every prefix.
            ax.fill_between(budgets, samples.min(axis=0), samples.max(axis=0), color="0.8", alpha=0.6, label="Random min–max (30 seeds)")
        # Plot methods in the same order and color on both axes.
        for name, label in names.items():
            # Coverage uses the mean of thirty random orders and one frozen order per learned method.
            if kind == "coverage":
                # Express the unique count as a percent of the full validated universe.
                values = samples.mean(axis=0) if name == "random" else np.asarray(curves[name][1:]) * 100 / fault_count
                # Identify the statistic used for the random line.
                legend = "Random mean" if name == "random" else label
            # Runtime uses each method's actual simulations and measured all-pool costs.
            else:
                # Take a pointwise median across the three measured replays.
                values = np.median([run[name]["online_seconds"][1:] for run in runs], axis=0)
                # Label the only random permutation for which timings were taken.
                legend = "Random (seed 0)" if name == "random" else label
            # Draw the entire prefix curve from one through one thousand patterns.
            ax.plot(budgets, values, label=legend, linewidth=1.7)
        # A logarithmic horizontal scale makes the earliest prefixes readable.
        ax.set_xscale("log")
        # Display both axes in their native units with clearly labeled titles.
        ax.set_xlabel("Patterns simulated in ranked order")
        # Select the actual measured quantity for this vertical axis.
        ax.set_ylabel("Distinct faults detected (% of 864)" if kind == "coverage" else "Component-accounted online time (seconds)")
        # Use logarithmic time to show the all-pool feature cost at small prefixes.
        if kind == "runtime":
            # All simulated prefixes have a strictly positive duration.
            ax.set_yscale("log")
        # Describe the experiment and the aggregation shown in each figure.
        ax.set_title("c432 held-out fault coverage" if kind == "coverage" else "c432 online cost · median of three replays")
        # Add light guide lines to aid reading off a budget or time.
        ax.grid(alpha=0.22)
        # Put the legend outside the data area.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
        # Save publication figures in the versioned results directory.
        fig.savefig(folder / f"c432_ranking_{kind}.png", dpi=150)
        # Release figure memory when this experiment runs in a notebook.
        plt.close(fig)


# Serialize a human-readable JSON artifact with a terminating newline.
def save_json(path, value):
    # Reject nonfinite numbers that would break strict JSON readers.
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


# Coordinate development, freezing, evaluation, and accounting in their required order.
def main():
    # Load only the predeclared protocol for this milestone.
    config = read_json(ROOT / CONFIG)
    # Locate small tracked results separately from regenerable records.
    results = ROOT / "results"
    # Keep bulk records out of version control.
    bulk = ROOT / "data/processed" / config["schema_version"]
    # Ensure a fresh clone has the destination folder.
    bulk.mkdir(parents=True, exist_ok=True)
    # Measure common circuit preparation outside the per-method comparison.
    start = perf_counter()
    # Read the original BENCH netlist and enumerate its complete uncollapsed universe.
    circuit = read_bench(ROOT / "data/raw/c432.bench")
    # Preserve undetected fault identifiers in the denominator.
    universe = {fault.id for fault in fault_universe(circuit)}
    # Stop before hashing evidence or creating the development pool.
    common = perf_counter() - start
    # Validate independent comparisons before doing any labeling.
    pilot, features = verify_sources(ROOT, universe)
    # Reproduce the original pilot distribution without filtering.
    dev = generate_patterns(len(circuit.inputs), config["development_count"], config["development_seed"])
    # Preserve a separate set of feature-row identities for the label join.
    dev_ids = identities(dev)
    # Compute the development matrix and both offline preparation costs.
    matrix, development_features = extract_matrix(circuit, dev)
    # Compare actual metadata and values against the earlier independent artifacts.
    csv_hash = matrix_hash(dev_ids, matrix)
    # Require the exact original feature table and ordered identities.
    if digest(dev_ids) != features["candidates_sha256"] or csv_hash != features["feature_csv_sha256"]:
        # Reject reordered rows as well as changes to the numerical features.
        raise ValueError("Development features or input identities differ from milestone 03.")
    # Begin the one-time development labeling timer.
    start = perf_counter()
    # Regenerate every full label independently of the feature routine.
    development = label_pool(circuit, dev, universe)
    # Stop after label assembly, before quality checks and file writes.
    development_labeling = perf_counter() - start
    # Check actual candidate IDs and bits before pairing features with counts.
    check_alignment(dev_ids, development)
    # Hash precisely the fields fingerprinted in the original pilot.
    label_hash = digest(development)
    # No supervised fitting is permitted until regeneration reproduces those exact rows.
    if label_hash != pilot["labels_sha256_excluding_timing"]:
        # Stop if candidate order, bits, counts, or complete detection sets changed.
        raise ValueError("Development label fingerprint differs from the original pilot.")
    # Complete all model selection and fresh final fits before generating test candidates.
    models, split, selection = fit_development(config, dev, matrix, development, len(universe))
    # Draw the independent pool only after the development stage returns.
    test = generate_patterns(len(circuit.inputs), config["test_count"], config["test_seed"])
    # Fail if any complete pattern crosses the development/test boundary.
    require_disjoint(dev, test)
    # Freeze all label-free test scores, ties, and random permutations.
    frozen = freeze_orders(circuit, test, models, config)
    # Identify the exact candidate population associated with these scores.
    test_ids = identities(test)
    # Include actual test inputs in the frozen artifact to support independent joins.
    frozen["candidates"] = test_ids
    # Write the immutable-by-convention snapshot before any test fault simulation.
    save_json(bulk / "frozen.json", frozen)
    # Measure evaluation-only labeling separately from all deployable costs.
    start = perf_counter()
    # Obtain test ground truth for the first time in this workflow.
    labels = label_pool(circuit, test, universe)
    # Stop the evaluation-only timer before equality checks or writing results.
    evaluation_labeling = perf_counter() - start
    # Confirm evaluation labels refer to the exact candidates frozen above.
    check_alignment(frozen["candidates"], labels)
    # Measure and verify all 15 ordered full-pool replays.
    runs = replay(circuit, test, labels, models, frozen, config)
    # Calculate distinct coverage and count diagnostics after replay verification.
    compact, curves, random_curves = evaluate(frozen, labels, runs, config["report_budgets"], len(universe))
    # Save the full development and held-out labels in original row order.
    for name, rows in (("development", development), ("test", labels)):
        # Write one complete, deterministic label record per line.
        (bulk / f"{name}.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    # Preserve splits, complete curves, and raw phase and prefix timings for audit.
    save_json(bulk / "evaluation.json", {"split": split, "curves": curves, "random_curves": random_curves, "replays": runs})
    # Draw only verified results and pair random timing with its actual order.
    plot_results(results, curves, random_curves, runs, len(universe))
    # Collect the exact code, protocol, and independent evidence used by this run.
    sources = pilot["source_sha256"] | features["source_sha256"]
    # Add the ranking implementation and the records it relies on.
    paths = [CONFIG, "scripts/run_ranking_experiment.py", "requirements-lock.txt"]
    # Fingerprint the numerical operations used for ordering and coverage.
    paths.extend(["src/dft_effectiveness/ranking.py", "src/dft_effectiveness/coverage.py"])
    # Include the original checksums and both raw files.
    paths.extend(["data/raw/SHA256SUMS", "data/raw/c432.bench", "data/raw/c17.bench"])
    # Bind the evidence to the actual bytes of the prior milestones.
    evidence = ["c17_fault_validation", "c432_fault_validation", "gates_and_branches_fault_validation"]
    # Include the two reports used to verify development rows.
    evidence.extend(["c432_pilot_summary", "c432_feature_summary"])
    # Store repository-relative names so the run can be verified on another machine.
    paths.extend(f"results/{name}.json" for name in evidence)
    # Attach exact file digests to the compact versioned report.
    sources.update({path: file_hash(ROOT / path) for path in paths})
    # Retain bulk-artifact hashes separately because evaluation contains measured times.
    bulk_files = ("development.jsonl", "test.jsonl", "frozen.json", "evaluation.json")
    # Summarize verified dimensions and the identities that reproduce this split.
    dataset = {
        # Record the development value for this experiment.
        "development": len(dev),
        # Count the rows used to fit each trial.
        "training": len(split["training"]),
        # Count the rows used to choose supervised settings.
        "validation": len(split["validation"]),
        # Record the test value for this experiment.
        "test": len(test),
        # Count distinct development bit strings without discarding rows.
        "development_unique": len(set(dev)),
        # Count distinct held-out bit strings.
        "test_unique": len(set(test)),
        # The disjointness check above succeeded for the full bit strings.
        "overlap": 0,
        # Record the fixed input width before training-only constant removal.
        "features": len(FEATURE_NAMES),
        # Count columns with a nonzero observed range in development.
        "varying": int(np.count_nonzero(np.ptp(matrix, axis=0))),
        # Keep every validated fault in the denominator.
        "faults": len(universe),
        # Finish this set of related report fields.
    }
    # Describe this machine and numerical environment for timing interpretation.
    environment = {
        # Record the operating system where the replay ran.
        "platform": platform.platform(),
        # Capture the machine architecture for timing comparisons.
        "machine": platform.machine(),
        # Record the Python interpreter version.
        "python": platform.python_version(),
        # Identify the array library used for the matrices.
        "numpy": np.__version__,
        # Identify the version that fitted all numerical models.
        "sklearn": sklearn.__version__,
        # Record the requested limit for supported numerical thread pools.
        "threadpoolctl_limit": 1,
        # The fixed protocol uses one worker for the forest.
        "forest_workers": 1,
        # Finish this set of related report fields.
    }
    # Save measured costs according to when they are incurred.
    timing = {
        # Parsing and preparing the full fault list are shared by all methods.
        "common_parse_universe_seconds": common,
        # Preserve offline topology and extraction times separately.
        "development_features": development_features,
        # Count the one-time cost of acquiring the development labels.
        "development_labeling_seconds": development_labeling,
        # Keep ground-truth acquisition outside the online cost.
        "evaluation_only_test_labeling_seconds": evaluation_labeling,
        # Finish this set of related report fields.
    }
    # Make protocol settings, limitations, and every selected configuration self-contained.
    summary = {
        # Embed the exact grids, random seeds, budgets, and selection rule.
        "protocol": config,
        # Record hardware and software for interpreting local timings.
        "environment": environment,
        # Record dimensions of the checked development and final pools.
        "dataset": dataset,
        # Allow a reader to verify the code and evidence used in this run.
        "source_sha256": sources,
        # Keep the development decisions together with their timing evidence.
        "selection": selection,
        # Separate shared setup and label acquisition from the online comparison.
        "timing": timing,
        # Record the test value for this experiment.
        "test": compact,
        # Finish this set of related report fields.
    }
    # Store deterministic and run-specific evidence with explicit names.
    summary["fingerprints"] = {
        # Fingerprint the full ordered pilot labels without timings.
        "development_labels": label_hash,
        # Match every development feature and ID to milestone 03.
        "development_feature_csv": csv_hash,
        # Identify the original pilot inputs in generation order.
        "development_candidates": digest(dev_ids),
        # Retain the exact training and validation index lists or their digest.
        "split": digest(split),
        # Identify the disjoint test inputs before labeling.
        "test_candidates": digest(test_ids),
        # Identify the ordered held-out ground truth.
        "test_labels": digest(labels),
        # Identify the pre-label method permutations, including the timed random seed.
        "frozen_orders": digest(frozen["orders"]),
        # Finish this set of related report fields.
    }
    # Record the exact bulk files that correspond to this measured summary.
    summary["bulk_sha256"] = {name: file_hash(bulk / name) for name in bulk_files}
    # Spell out exclusions that matter when interpreting a time-to-coverage result.
    summary["online_scope"] = "All-pool topology, extraction/matrix assembly, scoring, ordering, then prefix detector calls. Random uses seed 0 and pays only ordering and detector costs. Excludes common parsing/universe, candidate generation, offline work, evaluation labels, equality checks, coverage bookkeeping and file I/O. Three repetitions describe this machine and workload."
    # Publish the compact summary last, after all checks and artifacts succeed.
    save_json(results / "c432_ranking_summary.json", summary)
    # Give command-line users a clear completion marker.
    print(f"Verified {len(test)} held-out candidates and {len(runs)} full replays per method.")


# Execute the experiment only when invoked as a script.
if __name__ == "__main__":
    # Keep numerical routines single-threaded for comparable repeated costs.
    with threadpool_limits(limits=1):
        # Run the complete development-to-test sequence once.
        main()
