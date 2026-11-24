"""Nested circuit-family validation of the five ranking methods on ISCAS-85 development circuits."""

import platform
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import run_ranking_experiment as ranking
import sklearn
from threadpoolctl import threadpool_limits
from validate_faults import source_hashes

from dft_effectiveness import fault_universe, read_bench
from dft_effectiveness.ranking import (
    SPEModel,
    extract_matrix,
    generate_patterns,
    make_model,
    require_disjoint,
    select_parameters,
)

# Locate the checkout independently of the shell working directory.
ROOT = Path(__file__).resolve().parents[1]
# Store the fixed group assignments and seeds separately from the measurements.
PROTOCOL = "configs/cross_circuit_v1.json"


# Keep the training rows of each circuit together with their own fault denominator.
@dataclass
# Only the development candidate pool enters this training representation.
class TrainingPool:
    # Keep the whitelist matrix separate from identities and label metadata.
    matrix: np.ndarray
    # Supervised regression predicts complete per-pattern counts.
    counts: np.ndarray
    # Validation utility uses complete distinct fault identities within a circuit.
    detections: list
    # Unobserved faults stay in the coverage denominator.
    fault_count: int


# Leave a whole related family out at both validation levels.
def family_splits(families):
    # Treat the list of circuit tuples as the partition, keeping the nested pair intact.
    for index, held in enumerate(families):
        # Make a fresh list containing only the other families.
        yield families[:index] + families[index + 1:], held


# Restrict access to data by building a dictionary of eligible training circuits.
def subset(pools, families):
    # Include every circuit in each listed family, in declared order.
    return {name: pools[name] for family in families for name in family}


# Stack development data by circuit, never joining detected-fault IDs across circuits.
def stack_training(pools):
    # Concatenate feature rows in exactly the same order as their target counts.
    x = np.concatenate([pool.matrix for pool in pools.values()])
    # Retain the original numeric supervised target for every training row.
    y = np.concatenate([pool.counts for pool in pools.values()])
    # Return only numeric arrays to the fitting pipelines.
    return x, y


# Select parameters with a second group split entirely inside the eligible training families.
def select_settings(pools, families, config):
    # Save each trial's aggregate score and its inner validation circuits.
    evidence = {}
    # Keep one winning setting per supervised method.
    winners = {}
    # Use the original fixed grid and its declared order for exact ties.
    for name, grid in config["models"].items():
        # Collect scores for whole families, even when a family contains two circuits.
        family_scores = []
        # Retain per-circuit inner trial metrics for auditing the choice.
        by_circuit = {}
        # Fit every trial only on families outside this inner validation group.
        for training, held in family_splits(families):
            # Restrict training rows before fitting scalers, PCA or estimators.
            x, y = stack_training(subset(pools, training))
            # Measure each circuit separately to respect different fault universes.
            circuit_scores = []
            # The paired family shares a split while retaining separate coverage curves.
            for circuit in held:
                # Validation rows never enter the fit performed by the existing selector.
                val = pools[circuit]
                # Use the established coverage and RMSE implementation for every trial.
                _, trials = select_parameters(
                    # Supply counts only from training and full sets only for this validation circuit.
                    name, grid, x, y, val.matrix, val.detections,
                    # Score distinct full-universe fractions at the four original selection budgets.
                    config["validation_budgets"], val.fault_count, config["model_seed"], config["validation_tie_seed"],
                    # Complete this circuit-specific validation call.
                )
                # Store per-trial errors and utilities in the exact declared grid order.
                scores = [[t["coverage_score"], t["count_rmse"]] for t in trials]
                # Retain the circuit's evidence without using its size as a weight.
                by_circuit[circuit] = scores
                # Include this circuit in its family's arithmetic mean.
                circuit_scores.append(scores)
            # Average the two related implementations before pooling across families.
            family_scores.append(np.mean(circuit_scores, axis=0))
        # Weight eligible validation families equally, separately for each trial and metric.
        means = np.mean(family_scores, axis=0)
        # Prefer higher unique coverage, lower count RMSE and then earlier grid entries.
        best = min(range(len(grid)), key=lambda i: (-means[i, 0], means[i, 1], i))
        # Reuse the declared hyperparameters exactly as entered in the baseline grid.
        winners[name] = grid[best]
        # Preserve enough evidence to recompute each choice.
        evidence[name] = {"by_validation_circuit": by_circuit, "family_means": means.tolist(), "winner_index": best}
    # Keep the selected parameters separate from the full selection evidence.
    return winners, evidence


# Verify original bytes, model semantics and independently compared reference outputs.
def checked_circuit(name, spec):
    # Read this development circuit only after the protocol membership check.
    source = ROOT / f"data/raw/{name}.bench"
    # Parse real ports and gate definitions in dependency order.
    circuit = read_bench(source)
    # Preserve every modeled stem and branch fault, including undetecteds.
    universe = {fault.id for fault in fault_universe(circuit)}
    # Reuse the existing independent evidence format for all four circuits.
    report = ranking.read_json(ROOT / f"results/{name}_fault_validation.json")
    # Require matching source, benchmark and zero mismatches for both engines.
    ranking.check_report(report, ranking.file_hash(source), source_hashes(ROOT))
    # Validate the original checksum manifest separately from the new acquisition manifest.
    manifest = "SHA256SUMS" if name == "c432" else "SHA256SUMS.cross-circuit"
    # Locate each actual file independently by its repository-relative name.
    checksums = dict(line.split()[::-1] for line in (ROOT / "data/raw" / manifest).read_text().splitlines())
    # Reject a modified benchmark even if a generated file refers to that modified copy.
    if checksums[f"data/raw/{name}.bench"] != report["netlist_sha256"]:
        # Report a provenance failure before training or labeling.
        raise ValueError(f"Unexpected raw circuit bytes: {name}")
    # Compare fault identities as well as counts to the independent enumerator.
    if set(report["fault_ids"]) != universe or report["fault_count"] != len(universe):
        # Stop if either model could use a different coverage denominator.
        raise ValueError(f"Independent fault universe differs: {name}")
    # Reproduce the new independent reference vectors for the acquisition check.
    if name in spec["reference_seeds"]:
        # The reference protocol explicitly includes the two extremes.
        width = len(circuit.inputs)
        # Generate typical binary examples with a separate reference-only seed.
        random_inputs = generate_patterns(width, spec["reference_random_count"], spec["reference_seeds"][name])
        # Convert all checked vectors to the same bit-string representation used in the report.
        reference = ranking.identities([(0,) * width, (1,) * width] + random_inputs)
        # Reject incomplete evidence or an unexpected reference sample.
        if [r["inputs"] for r in reference] != report["patterns"]:
            # Name the circuit whose independent validation needs repeating.
            raise ValueError(f"Reference patterns differ: {name}")
    # Verify that every healthy and faulty vector was compared for each reference input.
    if report["output_vectors_compared"] != len(report["patterns"]) * (len(universe) + 1):
        # Reject partial evidence rather than extrapolating from missing comparisons.
        raise ValueError(f"Incomplete independent comparisons: {name}")
    # Reserve reference patterns from both training and evaluation.
    reference_bits = {tuple(map(int, bits)) for bits in report["patterns"]}
    # Return circuit-local semantics and independent reference identities.
    return circuit, universe, reference_bits


# Freeze the held-family permutations using only models fitted on the other families.
def fit_outer(pools, families, config):
    # Time selection and refitting as separate offline stages.
    start = perf_counter()
    # Only the allowed outer training circuits exist in this mapping.
    winners, trials = select_settings(pools, families, config)
    # Include validation prediction and coverage calculations in the tuning cost.
    tuning = perf_counter() - start
    # Start the full-training-family refit timer.
    start = perf_counter()
    # Build the feature matrix shared by the new model fits in this fold.
    matrix, counts = stack_training(pools)
    # Fit each chosen supervised pipeline once on the eligible training families.
    models = {name: make_model(name, p, config["model_seed"]).fit(matrix, counts) for name, p in winners.items()}
    # Fit the fixed 95% PCA novelty model without target labels.
    models["spe"] = SPEModel(config["spe_variance"]).fit(matrix)
    # Keep refitting outside all held-family online timing curves.
    refit = perf_counter() - start
    # Record the actual number of components retained from these training circuits.
    dimensions = {"pca_ridge": int(models["pca_ridge"]["pca"].n_components_), "spe": int(models["spe"].pca_.n_components_)}
    # Return both fitted objects and the data needed to audit the training fold.
    details = {"training_families": families, "selected": winners, "inner_trials": trials,
               # Distinguish numerical compression and offline costs.
               "dimensions": dimensions, "tuning_seconds": tuning, "refit_seconds": refit}
    # Keep measured fold costs separate from online deployment costs.
    return models, details


# Execute the fixed outer study without consuming the reserved final circuit.
def main():
    # Load family assignments and distinct train/evaluation seeds.
    spec = ranking.read_json(ROOT / PROTOCOL)
    # Inherit candidate ranking, grid, budgets, random permutations and timing components.
    config = ranking.read_json(ROOT / spec["ranking_protocol"])
    # The outer fold iterator operates on complete lists of circuits in each family.
    families = spec["families"]
    # Fix the study membership so accidental edits cannot consume the final benchmark.
    if families != [["c432"], ["c880"], ["c499", "c1355"]] or spec["reserved_final"] != "c1908":
        # Explain the family and final-test contract.
        raise ValueError("Expected three development families and c1908 reserved for final testing.")
    # Keep large per-candidate measurements out of version control.
    bulk = ROOT / "data/processed/cross_circuit_v1"
    # Persist a separate record of each fold's data and model selection.
    folds, pools, preparation, benchmarks = {}, {}, {}, {}
    # Preserve identities in order to verify disjoint reference, training and outer pools.
    occupied = set()
    # Index each sampled candidate pool by its actual circuit.
    for family in families:
        # Prepare each implementation separately, even inside the paired family.
        for name in family:
            # Time common preparation and provenance outside the ranking cost.
            start = perf_counter()
            # Independent label validation precedes any new training.
            circuit, universe, reference = checked_circuit(name, spec)
            # Record one shared setup cost per circuit.
            setup = perf_counter() - start
            # Keep the reference vectors out of training and evaluation on that circuit.
            occupied.update(reference)
            # Preserve objects so each replay evaluates the same checked raw netlist.
            benchmarks[name] = circuit, universe
            # Recreate the previously fingerprinted training pool for c432.
            patterns = generate_patterns(len(circuit.inputs), spec["pool_size"], spec["training_seeds"][name])
            # Keep related circuits and all previously sampled rows disjoint where widths match.
            require_disjoint(occupied, patterns)
            # Preserve every row and register its full vector for the later test disjointness check.
            occupied.update(patterns)
            # Produce the whitelist matrix with its label-independent preparation costs.
            matrix, feature_cost = extract_matrix(circuit, patterns)
            # Charge offline acquisition of training counts and complete sets separately.
            start = perf_counter()
            # Simulate each training pattern without dropping any previously detected fault.
            labels = ranking.label_pool(circuit, patterns, universe)
            # Stop the offline timer before joins, artifact writing or hashing.
            labeling = perf_counter() - start
            # Match the original bit string and ID for every feature/label join.
            ids = ranking.identities(patterns)
            # Reject reordered or misidentified training data.
            ranking.check_alignment(ids, labels)
            # Fingerprint the whitelisted features, identities and ordered full labels.
            matrix_hash, label_hash = ranking.matrix_hash(ids, matrix), ranking.digest(labels)
            # Confirm reuse of the original, independently fingerprinted c432 development pool.
            if name == "c432":
                # Load the published deterministic training fingerprints.
                prior = ranking.read_json(ROOT / "results/c432_ranking_summary.json")["fingerprints"]
                # Refuse changes to development labels or the healthy feature representation.
                if matrix_hash != prior["development_feature_csv"] or label_hash != prior["development_labels"]:
                    # An incompatible training representation invalidates the comparison.
                    raise ValueError("Original c432 feature or label fingerprint mismatch.")
            # Store per-circuit arrays, retaining fault identifiers only for distinct coverage.
            pools[name] = TrainingPool(matrix, np.array([r["detection_count"] for r in labels]),
                                       # Keep full fault sets separate across benchmark namespaces.
                                       [r["detected_faults"] for r in labels], len(universe))
            # Record sufficient input, label and cost information to repeat each fold.
            preparation[name] = {"features": feature_cost, "labeling_seconds": labeling, "setup_seconds": setup,
                                 # Record hashes of the actual ordered data used to fit models.
                                 "feature_csv_sha256": matrix_hash, "labels_sha256": label_hash}
            # Create a per-circuit destination that never mixes fault IDs between implementations.
            folder = bulk / name
            # Support regeneration from a clean checkout.
            folder.mkdir(parents=True, exist_ok=True)
            # Save the original training label rows for reproducible offline audits.
            ranking.save_json(folder / "training.json", labels)
    # Store outer models and healthy orders until every evaluation ranking has been frozen.
    held_out = {}
    # Complete all nested training and freezes before any outer evaluation labels are opened.
    for training, held in family_splits(families):
        # Restrict the hyperparameter search and full refits to outer training circuits.
        models, fold = fit_outer(subset(pools, training), training, config)
        # Record exactly which related circuits were excluded from fitting.
        folds["+".join(held)] = fold
        # Rank each held-out circuit independently with the same fold-specific fitted models.
        for name in held:
            # Use the original untouched test rule for each fresh outer validation pool.
            circuit, _ = benchmarks[name]
            # Generate unfiltered candidates from the prescribed independent circuit seed.
            patterns = generate_patterns(len(circuit.inputs), spec["pool_size"], spec["evaluation_seeds"][name])
            # Reject any shared vectors across the ranking, independent-check or training pools.
            require_disjoint(occupied, patterns)
            # Keep this pool disjoint from all later outer evaluation inputs too.
            occupied.update(patterns)
            # Only healthy features, fitted models and label-independent seeds enter this call.
            frozen = ranking.freeze_orders(circuit, patterns, models, config)
            # Bind predictions and orders to their actual circuit-local inputs and row IDs.
            frozen["candidates"] = ranking.identities(patterns)
            # Freeze the complete rankings before simulating any outer validation candidate.
            ranking.save_json(bulk / name / "frozen.json", frozen)
            # Reuse this exact fitted fold for all three timing replays later.
            held_out[name] = patterns, models
    # Evaluate every held circuit only after all four independent ordering snapshots exist.
    measurements = {}
    # Process the recorded folds without changing any ranking or hyperparameter.
    for name, (patterns, models) in held_out.items():
        # Recover the circuit and its own full-universe denominator.
        circuit, universe = benchmarks[name]
        # Retain the exact published pre-label orderings throughout evaluation.
        folder = bulk / name
        # Read the on-disk freeze used for the subsequent report.
        frozen = ranking.read_json(folder / "frozen.json")
        # Time evaluation-only acquisition separately from online work.
        start = perf_counter()
        # Compute independent full-set ground truth for every held-out pattern.
        labels = ranking.label_pool(circuit, patterns, universe)
        # Exclude test labeling from deployment time.
        evaluation_labeling = perf_counter() - start
        # Match each label to the bit vector and row that was scored.
        ranking.check_alignment(frozen["candidates"], labels)
        # Rotate execution order and check every replayed full fault set after stopping the clock.
        runs = ranking.replay(circuit, patterns, labels, models, frozen, config)
        # Use each circuit's true denominator at every budget and coverage threshold.
        metrics, curves, random_curves = ranking.evaluate(frozen, labels, runs, config["report_budgets"], len(universe))
        # Save full prefix measurements for independent verification of compact results.
        ranking.save_json(folder / "evaluation.json", {"labels": labels, "replays": runs})
        # Add paired median online times at fixed budgets even when a threshold is unreachable.
        times = {}
        # Pair each fixed-prefix cost with its own order and all three measured replays.
        for method in curves:
            # Form a table with one row per replay and one column per prefix.
            readings = np.array([run[method]["online_seconds"] for run in runs])
            # Select the median at each prespecified reporting budget.
            times[method] = {b: float(np.median(readings[:, b])) for b in config["report_budgets"]}
        # Record the number of patterns each of the thirty random permutations needed for 98%.
        crossings = {}
        # Retain explicit nulls when even the full pool misses 98 percent.
        for seed, curve in random_curves.items():
            # Use integer comparisons so the first crossing requires enough whole faults.
            crossings[seed] = next((k for k, n in enumerate(curve) if 100 * n >= 98 * len(universe)), None)
        # Preserve machine-specific and deterministic evidence in the same circuit record.
        metrics["fault_count"] = len(universe)
        # Report actual prefix costs even for circuits that never reach a target.
        metrics["median_online_seconds"] = times
        # Keep the thirty random first-crossing counts in permutation-seed order.
        metrics["random_patterns_to_98"] = crossings
        # Keep the full held-circuit labeling cost outside the online timer.
        metrics["evaluation_labeling_seconds"] = evaluation_labeling
        # Bind the summary to the exact training rows, immutable orders and timed measurements.
        files = ("training.json", "frozen.json", "evaluation.json")
        # Hash the source bytes for each circuit-local bulk artifact.
        metrics["bulk_sha256"] = {f: ranking.file_hash(folder / f) for f in files}
        # Keep circuit results separate even for the related c499/c1355 implementations.
        measurements[name] = metrics
        # Mark progress only after the circuit's fifteen complete replays have passed.
        print(f"Verified {name}: {curves['random'][-1]}/{len(universe)} faults.", flush=True)
    # Bind the run to both the historical ranking code and the new protocol and inputs.
    paths = [PROTOCOL, spec["ranking_protocol"], "scripts/run_cross_circuit.py", "scripts/validate_cross_circuits.py",
             # Include matrix preparation, metric calculation, scoring, simulation evidence and environment pins.
             "scripts/run_ranking_experiment.py", "src/dft_effectiveness/ranking.py", "src/dft_effectiveness/features.py",
             # Include full-universe coverage and the two acquisition manifests.
             "src/dft_effectiveness/coverage.py", "data/raw/SHA256SUMS.cross-circuit", "data/raw/SHA256SUMS", "requirements-lock.txt"]
    # Fingerprint each individual raw netlist and its independent comparisons.
    for name in measurements:
        # Keep the exact circuit semantics and the checked output counts verifiable.
        paths.extend([f"data/raw/{name}.bench", f"results/{name}_fault_validation.json"])
    # Include simulator and independent reference sources in reproducibility metadata.
    sources = source_hashes(ROOT) | {p: ranking.file_hash(ROOT / p) for p in paths}
    # Identify the numerical environment used for measured timings.
    environment = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                   # Both model fitting and scoring use the original thread-pool constraint.
                   "sklearn": sklearn.__version__, "threadpool_limit": 1}
    # Publish the summary only after all four circuits have completed verification.
    summary = {"protocol": spec, "environment": environment, "source_sha256": sources, "folds": folds,
               # Separate development preparation from held-circuit evidence and online costs.
               "preparation": preparation, "circuits": measurements}
    # Save compact settings, coverage, target timings and the original three raw measurements.
    ranking.save_json(ROOT / "results/cross_circuit_summary.json", summary)


# Run the benchmark through the same single-thread numerical context as the original study.
if __name__ == "__main__":
    # Limit supported linear algebra and estimator pools for comparable measurements.
    with threadpool_limits(limits=1):
        # Carry out selection, freezing and final evaluation of the development folds.
        main()
