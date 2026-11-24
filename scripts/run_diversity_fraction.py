"""Compare input diversity and normalized regressors on the published development folds."""

import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import run_cross_circuit as cross
import run_ranking_experiment as ranking
import sklearn
from scipy.stats import spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from dft_effectiveness.coverage import cumulative_coverage
from dft_effectiveness.ranking import (
    coverage_objective,
    extract_matrix,
    generate_patterns,
    make_model,
    ranked_order,
    require_disjoint,
)

# Locate data and evidence in the checkout containing this script.
ROOT = Path(__file__).resolve().parents[1]
# Fix the choices for this follow-up before ranking the four outer pools.
PROTOCOL = "configs/diversity_fraction_v1.json"


# Yield the next candidate so a small budget pays only for its own selection work.
def diverse_indices(patterns, seed):
    # Pack equal-width binary rows into bytes to compare eight bits at a time.
    packed = np.packbits(np.asarray(patterns, dtype=np.uint8), axis=1)
    # Shuffle row positions once, providing both the first choice and stable tie priority.
    priority = ranking.random_order(len(patterns), seed)
    # Put vectors in tie-priority order so argmax resolves ties by the earliest position.
    packed = packed[priority]
    # Initialize each minimum above the largest possible within-circuit Hamming distance.
    nearest = np.full(len(priority), packed.shape[1] * 8 + 1, dtype=int)
    # Select the first row in the seeded priority list.
    chosen = 0
    # Return all candidates, including rows representing identical bit vectors.
    for _ in range(len(priority)):
        # Return the original candidate index before doing work for any later prefix.
        yield priority[chosen]
        # Permanently exclude this position without removing other copies of its input vector.
        nearest[chosen] = -1
        # Count differing bits from the most recently selected input, ignoring zero padding.
        distance = np.bitwise_count(packed ^ packed[chosen]).sum(axis=1, dtype=int)
        # Retain each remaining input's smallest distance to the entire selected set.
        np.minimum(nearest, distance, out=nearest)
        # The common input width makes integer distances and normalized distances rank identically.
        chosen = int(nearest.argmax())


# Fit a fresh model on fractions normalized separately inside each circuit.
def fit_model(method, setting, pools, seed):
    # Concatenate complete training rows only for the eligible family or families.
    x = np.concatenate([p.matrix for p in pools.values()])
    # Divide before concatenating, since circuits have different-sized fault universes.
    y = np.concatenate([p.counts / p.fault_count for p in pools.values()])
    # Reuse the established standardized ridge pipeline.
    if method == "ridge":
        # The ridge penalty is the only selected hyperparameter of this model.
        model = make_model("ridge", setting, seed)
    # The nonlinear comparator is one shallow regression tree.
    else:
        # Fix tree randomness and use the predeclared depth and leaf-size settings.
        tree = DecisionTreeRegressor(**setting, random_state=seed)
        # Learn the mask and scaler on the same fitting rows as the tree.
        model = make_pipeline(VarianceThreshold(), StandardScaler(), tree)
    # Fit the predictor on the per-pattern fraction of its own circuit's faults.
    return model.fit(x, y)


# Choose settings only from the two families available inside the outer training fold.
def tune(training, families, config, rules):
    # Retain the same ridge penalties as in the count-target study.
    grids = {"ridge": [{"alpha": a} for a in rules["ridge_alphas"]]}
    # Hold minimum leaf size fixed while varying only tree depth.
    grids["tree"] = [{"max_depth": d, "min_samples_leaf": rules["tree_min_samples_leaf"]} for d in rules["tree_depths"]]
    # Record both the winners and the evidence for every evaluated candidate setting.
    selected, trials = {}, {}
    # Train independent pipelines for each supervised method.
    for method, grid in grids.items():
        # Keep configurations in declared order for deterministic final tie breaking.
        trials[method] = []
        # Evaluate one setting across both inner folds.
        for setting in grid:
            # Keep each validation circuit's utility and regression error separate.
            per_circuit = {}
            # Weight each held family once, regardless of the number of circuits it contains.
            family_metrics = []
            # Train on one eligible family and validate on the other, in both directions.
            for fitting, held in cross.family_splits(families):
                # Limit fitting to exactly the explicitly permitted circuit rows.
                model = fit_model(method, setting, cross.subset(training, fitting), config["model_seed"])
                # Evaluate each validation circuit against its own denominator.
                for name in held:
                    # Use only the training-pool partition of this inner validation circuit.
                    p = training[name]
                    # Predict fractions without refitting any transformation.
                    pred = model.predict(p.matrix)
                    # Rank by raw predicted score so clipping introduces no artificial ties.
                    order = ranked_order(pred, config["validation_tie_seed"])
                    # Use the original four validation budgets and full-universe utility.
                    coverage = coverage_objective(p.detections, order, config["validation_budgets"], p.fault_count)
                    # Evaluate absolute prediction scale using physically possible fractions.
                    error = np.clip(pred, 0, 1) - p.counts / p.fault_count
                    # Record the two validation metrics in selection priority order.
                    per_circuit[name] = [coverage, float(np.sqrt(np.mean(error**2)))]
                # Average both paired implementations before giving their family one vote.
                family_metrics.append(np.mean([per_circuit[n] for n in held], axis=0))
            # Average over validation families to obtain this setting's two scores.
            coverage, rmse = np.mean(family_metrics, axis=0).tolist()
            # Preserve the complete trial evidence for independent selection checks.
            trials[method].append({"setting": setting, "per_circuit": per_circuit, "coverage": coverage, "rmse": rmse})
        # Python's stable minimum keeps the first grid entry when both metrics tie.
        winner = min(trials[method], key=lambda t: (-t["coverage"], t["rmse"]))
        # Return only the selected settings for refitting.
        selected[method] = winner["setting"]
    # Keep model choices and selection evidence together for reporting.
    return selected, trials


# Construct an order and record both fixed costs and any incremental selection costs.
def make_order(method, circuit, patterns, models, seed):
    # Only input diversity has an incremental selection cost after the pool is prepared.
    increments = []
    # Random shuffling requires only candidate positions.
    if method == "random":
        # Charge the fixed seed-zero shuffle used for paired timing.
        start = perf_counter()
        # Build the entire baseline permutation the same way as the prior study.
        order = ranking.random_order(len(patterns), 0)
        # End the timer before constructing reporting metadata.
        costs = {"ordering_seconds": perf_counter() - start}
    # Diversity uses only candidate input bits, requiring no healthy circuit evaluations.
    elif method == "diversity":
        # Retain selection times in prefix order rather than charging an unrequested suffix.
        order = []
        # Place construction and first-use packing inside the first selection charge.
        start = perf_counter()
        # Create a suspended iterator without touching fault data.
        it = diverse_indices(patterns, seed)
        # Measure each step that a caller would request at a fixed budget.
        for _ in patterns:
            # Advance exactly one choice and include first-step setup in its measurement.
            index = next(it)
            # Stop the clock before appending report records.
            elapsed = perf_counter() - start
            # Save the chosen candidate in its original input-row numbering.
            order.append(index)
            # Preserve raw incremental costs for arbitrary prefix budgets.
            increments.append(elapsed)
            # Start the next selector measurement after bookkeeping.
            start = perf_counter()
        # All diversity work, including setup, has already been billed incrementally.
        costs = {}
    # Both fitted estimators score every input before descending-score ordering.
    else:
        # Reuse the existing measured topology, features, inference, and ordering components.
        order, scores, costs = ranking.learned_order(circuit, patterns, method, models[method], seed)
        # Preserve the raw fraction predictions for verifying scores and computing diagnostics.
        return order, costs, increments, scores
    # The two input-only methods have no predicted fault fractions.
    return order, costs, increments, None


# Time the four frozen orderings using the same simulator and validation checks as the baseline.
def replay(circuit, patterns, models, frozen, labels, config):
    # Rotation changes the position of each method between measured repetitions.
    names = list(frozen["orders"])
    # Preserve all three complete replay records.
    runs = []
    # Recreate each order and time only its own actual simulation prefixes.
    for rep in range(config["timing_repetitions"]):
        # Insertion order records the actual method execution sequence.
        run = {}
        # Rotate one position per replay.
        for method in names[rep:] + names[:rep]:
            # Repeat every step of ranking on the whole input pool.
            order, costs, increments, _ = make_order(method, circuit, patterns, models, config["test_tie_seed"])
            # Verify ordering outside the online timers.
            if order != frozen["orders"][method]:
                # A changed permutation would invalidate paired runtime and coverage.
                raise ValueError(f"Changed replay order for {method}")
            # Simulate the entire permutation, checking complete detection sets outside each timer.
            record = ranking.time_order(circuit, patterns, labels, order, costs)
            # Add only the Hamming selections needed to reach each simulated prefix.
            if increments:
                # Retain raw measurements as well as the cumulative component-accounted online time.
                record["selection_seconds"] = increments
                # Add one incremental decision cost per selected candidate.
                record["online_seconds"] = (np.cumsum([0.0, *increments]) + record["online_seconds"]).tolist()
            # Preserve timings in this repetition's actual method order.
            run[method] = record
        # Keep repetitions independent when computing medians.
        runs.append(run)
    # Return all checked detector and selection traces.
    return runs


# Evaluate one circuit using only its own full fault universe and its own labels.
def summarize(frozen, labels, runs, fault_count, config):
    # Preserve distinct fault identities for every unfiltered candidate.
    faults = [r["detected_faults"] for r in labels]
    # Compute the thirty random baseline curves including the seed used for timing.
    random_curves = [cumulative_coverage(faults, order) for order in frozen["random_orders"].values()]
    # Record coverage dispersion at each requested pattern budget.
    random_stats = {}
    # Calculate summaries across orderings of this same candidate pool.
    for b in config["report_budgets"]:
        # Coverage counts are whole distinct faults.
        values = [curve[b] for curve in random_curves]
        # Keep the mean and observed permutation range without treating them as independent pools.
        random_stats[str(b)] = {"mean": mean(values), "min": min(values), "max": max(values)}
    # Store quality and paired runtime together for each timed order.
    methods = {}
    # Evaluate each frozen order, including the seed-zero random comparison.
    for method, order in frozen["orders"].items():
        # Accumulate distinct faults in order, including the empty prefix at index zero.
        curve = cumulative_coverage(faults, order)
        # Summarize counts and paired median online seconds at every fixed budget.
        budgets = {}
        # Reuse the fixed evaluation budgets from the prior cross-circuit experiment.
        for b in config["report_budgets"]:
            # Pair each count with that method's own three prefix measurements.
            budgets[b] = {"faults": curve[b], "seconds": median(r[method]["online_seconds"][b] for r in runs)}
        # Determine first crossings using ceiling thresholds on the full circuit universe.
        targets = {p: ranking.target_cost(curve, runs, method, fault_count, p) for p in (90, 95, 98)}
        # Preserve unreached thresholds as null along with first-passage evidence.
        methods[method] = {"budgets": budgets, "targets": targets}
    # Evaluate predicted fractions on the held circuit as a secondary diagnostic.
    y = np.array([len(f) / fault_count for f in faults])
    # Report calibration error on clipped predictions and rank association on the actual scores used for ranking.
    for method, values in frozen["scores"].items():
        # A constant vector has undefined Spearman correlation.
        corr = float(spearmanr(values, y).statistic) if np.ptp(values) and np.ptp(y) else None
        # Keep prediction error separate from coverage utility.
        methods[method]["fraction_mae"] = float(np.mean(abs(np.clip(values, 0, 1) - y)))
        # Preserve the correlation or explicit null if the diagnostic is undefined.
        methods[method]["spearman"] = corr
    # Include all random crossing counts to put the timed seed in context.
    hits = [next((k for k, n in enumerate(c) if 100 * n >= 98 * fault_count), None) for c in random_curves]
    # Return compact evidence while full prefix traces remain regenerable in the ignored data directory.
    return {"fault_count": fault_count, "random_coverage": random_stats, "random_patterns_to_98": hits, "methods": methods}


# Execute the paired comparison with the original splits, data and denominators.
def main():
    # Load the fixed comparison and the published baseline against which it is paired.
    rules = ranking.read_json(ROOT / PROTOCOL)
    # Verify every historical input and pipeline dependency before using the prior results.
    prior = ranking.read_json(ROOT / rules["base_summary"])
    # Refuse to compare against stale netlists, validation evidence or training code.
    for path, expected in prior["source_sha256"].items():
        # Compare exact source bytes with the published run.
        if ranking.file_hash(ROOT / path) != expected:
            # Identify the changed dependency so it can be reviewed.
            raise ValueError(f"Baseline dependency changed: {path}")
    # Use circuit-family membership and seeds from the original paired comparison.
    spec = prior["protocol"]
    # Enforce the final-test seal and joint c499/c1355 membership before any circuit I/O.
    families = spec["families"]
    # Require the exact development-only study membership.
    if families != [["c432"], ["c880"], ["c499", "c1355"]] or spec["reserved_final"] != "c1908":
        # Protect the reserved circuit from training and evaluation.
        raise ValueError("Unexpected development families or reserved final circuit")
    # All budgets and random-order seeds come from the baseline protocol.
    config = ranking.read_json(ROOT / spec["ranking_protocol"])
    # Keep full replay traces and freezes separate from the historical experiment.
    bulk = ROOT / "data/processed/diversity_fraction_v1"
    # Store training matrices and test inputs, keeping each circuit's namespace separate.
    pools, evaluation, occupied = {}, {}, set()
    # Record offline data preparation costs independently of online costs.
    preparation = {}
    # Regenerate the exact original training and evaluation candidates without reading outer labels.
    for name in (n for family in families for n in family):
        # Begin offline provenance and data preparation.
        start = perf_counter()
        # Verify simulator sources, reference patterns and the exact fault identities.
        circuit, universe, reference = cross.checked_circuit(name, spec)
        # Exclude all independent reference vectors from fitting and evaluation.
        occupied.update(reference)
        # Create training inputs in the circuit's declared port order.
        train = generate_patterns(len(circuit.inputs), spec["pool_size"], spec["training_seeds"][name])
        # Check vector identities rather than relying on independent seeds alone.
        require_disjoint(occupied, train)
        # Protect training bits from later cross-family or within-circuit reuse.
        occupied.update(train)
        # Extract the exact finite numeric feature whitelist independently of training labels.
        x, _ = extract_matrix(circuit, train)
        # Regenerate labels deterministically, including on fresh clones with no bulk records.
        rows = ranking.label_pool(circuit, train, universe)
        # Verify complete bit strings and row IDs before training.
        ids = ranking.identities(train)
        # Check both aligned identities and the published feature/label fingerprints.
        ranking.check_alignment(ids, rows)
        # Retrieve the two source fingerprints produced before outer scoring in the earlier study.
        evidence = prior["preparation"][name]
        # Require the same matrix and complete fault sets before measuring a paired difference.
        if ranking.matrix_hash(ids, x) != evidence["feature_csv_sha256"] or ranking.digest(rows) != evidence["labels_sha256"]:
            # Stop if either the training inputs or labels changed.
            raise ValueError(f"Unmatched development data: {name}")
        # Leave raw counts intact here so normalization occurs by circuit in each fit.
        counts = np.array([r["detection_count"] for r in rows])
        # Keep all fault identities for the inner coverage objective.
        pools[name] = cross.TrainingPool(x, counts, [r["detected_faults"] for r in rows], len(universe))
        # Draw the same independent validation candidates used by the earlier published evaluation.
        patterns = generate_patterns(len(circuit.inputs), spec["pool_size"], spec["evaluation_seeds"][name])
        # Require disjointness from training, prior evaluations and independent reference samples.
        require_disjoint(occupied, patterns)
        # Preserve all bit-vector identities for subsequent checks.
        occupied.update(patterns)
        # Keep evaluation input vectors separate from the inner training representation.
        evaluation[name] = circuit, universe, patterns
        # Stop offline preparation before model selection and all replay timings.
        preparation[name] = perf_counter() - start
    # Keep each fold's eligible trained models available for its three replay repetitions.
    fits, folds = {}, {}
    # Fully freeze every circuit's order before generating any held-out labels in this experiment.
    for training, held in cross.family_splits(families):
        # Pass only the eligible families into nested selection.
        eligible = cross.subset(pools, training)
        # Measure the total inner search cost separately from refitting.
        start = perf_counter()
        # Select a setting for each regressor without admitting the outer family.
        selected, trials = tune(eligible, training, config, rules)
        # Record full search time including validation scoring and coverage calculation.
        tuning = perf_counter() - start
        # Time fitting fresh transforms and models on the full eligible families.
        start = perf_counter()
        # Use the selected settings without any additional outer-pool tuning.
        models = {m: fit_model(m, params, eligible, config["model_seed"]) for m, params in selected.items()}
        # Stop the clock before scoring held-out circuits.
        refit = perf_counter() - start
        # Save audit evidence for the groups and the chosen configurations.
        folds["+".join(held)] = {"training": training, "selected": selected, "trials": trials,
                                 # Offline costs are excluded from the measured online time.
                                 "tuning_seconds": tuning, "refit_seconds": refit}
        # Score the two related circuits separately using their common outer fit.
        for name in held:
            # Create the output folder under ignored bulk data.
            folder = bulk / name
            # Create parent directories when reproducing the study from a fresh clone.
            folder.mkdir(parents=True, exist_ok=True)
            # Retrieve the unlabeled candidates and their circuit for this outer fold.
            circuit, _, patterns = evaluation[name]
            # Preserve row identities alongside scores and complete permutations.
            frozen = {"candidates": ranking.identities(patterns), "orders": {}, "scores": {}}
            # Generate every random permutation independently of the circuit's labels.
            frozen["random_orders"] = {s: ranking.random_order(len(patterns), s) for s in config["random_order_seeds"]}
            # Freeze all four timed methods, with seed zero used for the random timing baseline.
            for method in ("random", "diversity", "ridge", "tree"):
                # Obtain the complete label-free permutation and any raw prediction scores.
                order, _, _, scores = make_order(method, circuit, patterns, models, config["test_tie_seed"])
                # Preserve every row, even if its score, input, or detection count is tied.
                frozen["orders"][method] = order
                # Regression diagnostics use predictions in original candidate order.
                if scores is not None:
                    # Store the unrounded scores used in the sort.
                    frozen["scores"][method] = scores
            # Retain this snapshot before any evaluation labels enter the process.
            ranking.save_json(folder / "frozen.json", frozen)
            # The paired members retain the common outer model for replay scoring.
            fits[name] = models
    # Collect compact measured outcomes separately by circuit.
    results = {}
    # Read each frozen order and then acquire the matching outer labels.
    for name, (circuit, universe, patterns) in evaluation.items():
        # Reopen the exact snapshot used in the published replay.
        folder = bulk / name
        # Preserve row order and ties from disk throughout the timed comparison.
        frozen = ranking.read_json(folder / "frozen.json")
        # Regenerate complete labels only after every held-out ranking has been frozen.
        labels = ranking.label_pool(circuit, patterns, universe)
        # Independently match every labeled row against its frozen input identity.
        ranking.check_alignment(frozen["candidates"], labels)
        # Measure and verify three rotating replays of all four methods.
        runs = replay(circuit, patterns, fits[name], frozen, labels, config)
        # Evaluate the fixed budget and threshold metrics on the same circuit population.
        outcome = summarize(frozen, labels, runs, len(universe), config)
        # Confirm all thirty random budget statistics match the historical comparison.
        if outcome["random_coverage"] != prior["circuits"][name]["random_coverage"]:
            # A changed baseline would invalidate paired conclusions.
            raise ValueError(f"Unmatched random coverage: {name}")
        # Store every individual cost and verified full label outside the tracked summary.
        ranking.save_json(folder / "evaluation.json", {"labels": labels, "replays": runs})
        # Bind the summary to the exact order and timing artifacts for this circuit.
        outcome["bulk_sha256"] = {p: ranking.file_hash(folder / p) for p in ("frozen.json", "evaluation.json")}
        # Save deterministic held-out label and candidate fingerprints independently of timing.
        outcome["labels_sha256"] = ranking.digest(labels)
        # Publish the complete record for this circuit.
        results[name] = outcome
        # Print progress only after all twelve full-circuit replays passed equality checks.
        print(f"Verified {name}: {len(patterns)} patterns, {len(runs)} replays per method.", flush=True)
    # Record the comparison's new inputs in addition to the baseline's already verified source list.
    paths = [PROTOCOL, rules["base_summary"], "scripts/run_diversity_fraction.py"]
    # Describe the numerical environment used for timing and fitting.
    environment = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                   # The threadpool limit applies during all numerical fitting and scoring.
                   "sklearn": sklearn.__version__, "threadpool_limit": 1}
    # Store model selection, offline costs and the paired online comparison in one report.
    report = {"rules": rules, "environment": environment, "folds": folds, "preparation_seconds": preparation,
              # Identify all added scientific inputs so the trace can be independently audited.
              "source_sha256": {p: ranking.file_hash(ROOT / p) for p in paths}, "circuits": results}
    # Publish only after every circuit and replay has passed.
    ranking.save_json(ROOT / "results/diversity_fraction_summary.json", report)


# Execute the fixed experiment when the module is invoked directly.
if __name__ == "__main__":
    # Match the prior experiment's supported numerical-thread settings.
    with threadpool_limits(limits=1):
        # Run every grouped training, freezing and timing stage.
        main()
