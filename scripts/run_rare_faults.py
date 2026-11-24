"""Rank held-family patterns by transferred probability of detecting an empirical rare fault."""

import platform
from math import ceil
from statistics import mean, median
from time import perf_counter

import build_rare_reference as reference
import numpy as np
import run_cross_circuit as cross
import run_diversity_fraction as paired
import run_ranking_experiment as ranking
import sklearn
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dft_effectiveness.coverage import cumulative_coverage
from dft_effectiveness.ranking import extract_matrix, generate_patterns


# Adapt the fixed classifier's positive probability to the shared timed scoring interface.
class RareProbability:
    # Retain an already fitted pipeline, including its training-only transforms.
    def __init__(self, model):
        # Keep model state unchanged across circuits and replays in this fold.
        self.model = model

    # The replay helper ranks descending numeric scores using the common seeded tie rule.
    def predict(self, matrix):
        # Training requires both binary classes, so column one is always the rare-hit class.
        return self.model.predict_proba(matrix)[:, 1]


# Fit only on explicitly eligible development families and check both classes before fitting.
def fit_fold(eligible, families, rules):
    # Keep each family's support visible, including circuits with an undefined target.
    support = {}
    # Accumulate training rows only from circuits with a nonempty reference rare set.
    matrices, targets = [], []
    # Protect against an outer circuit being accidentally included in the training argument.
    if set(eligible) != {name for family in families for name in family}:
        # Reject a mismatch instead of silently using excess rows.
        raise ValueError("Training data and eligible families disagree")
    # Require usable class support in each eligible family.
    supported = True
    # Pool rows without separating the related implementations.
    for family in families:
        # Count rare-positive and negative examples contributed by this family.
        positives, negatives = 0, 0
        # Preserve circuit-specific support even when one implementation has an empty map.
        for name in family:
            # An empty rare universe has undefined targets and contributes no supervised rows.
            matrix, target = eligible[name]
            # Record missing classes explicitly rather than interpreting missing labels as zeros.
            if target is None:
                # Preserve the reason there are no fitting rows for this circuit.
                support[name] = None
                # Move to another circuit in the same eligible training family.
                continue
            # Count the two classes from the original unfiltered candidates.
            positive = int(np.sum(target))
            # Retain negative counts to distinguish one-class and two-class families.
            negative = len(target) - positive
            # Track evidence for the published estimability check.
            support[name] = {"positive": positive, "negative": negative}
            # Add this circuit to the family-level support totals.
            positives += positive
            # Accumulate known negative examples too.
            negatives += negative
            # Preserve original row alignment when pooling matrices and binary targets.
            matrices.append(matrix)
            # Use this circuit's own frozen reference definition only.
            targets.append(target)
        # Require positive and negative examples somewhere in every fitting family.
        supported = supported and min(positives, negatives) > 0
    # If any family lacks a class, leave the supervised result explicitly unestimated.
    if not supported:
        # Random and input diversity remain available for descriptive comparisons.
        return None, support
    # Assemble binary targets only after verifying family boundaries.
    y = np.concatenate(targets)
    # Enforce the prespecified pooled minimum before any model is fitted.
    if min(np.bincount(y, minlength=2)) < rules["min_training_per_class"]:
        # Do not manufacture a fitted model by changing the rarity definition.
        return None, support
    # Use a fixed regularization level and compute balanced weights from training rows alone.
    classifier = LogisticRegression(**rules["classifier"])
    # Fit the constant mask, means and variances only on the eligible circuits.
    model = make_pipeline(VarianceThreshold(), StandardScaler(), classifier)
    # Estimate the probability-ranking score without accessing held-family reference maps.
    model.fit(np.concatenate(matrices), y)
    # Return a scorer for the existing measured inference pipeline.
    return RareProbability(model), support


# Evaluate a frozen order on one circuit at one prespecified rarity cutoff.
def profile(order, sets, rare, unseen, universe_size, budgets):
    # Intersect within this circuit's fault namespace.
    rare_hits = [s & rare for s in sets]
    # Count distinct rare faults through every prefix, keeping unobserved and common faults out.
    curve = cumulative_coverage(rare_hits, order)
    # Count total distinct fault IDs independently of the rarity subset.
    total = cumulative_coverage(sets, order)
    # Track discoveries among faults never seen in the independent rarity reference.
    unknown = cumulative_coverage([s & unseen for s in sets], order)
    # A positive pattern detects at least one rare fault; multiple hits still count once.
    positive = np.asarray([bool(s) for s in rare_hits])
    # A retrospective low-count stratum includes all ties at the median count.
    counts = np.array([len(s) for s in sets])
    # These evaluation-only labels cannot enter scoring or tie breaking.
    low = positive & (counts <= np.median(counts))
    # Count retrieved positive rows rather than summing their overlapping faults.
    found = np.cumsum(positive[order])
    # Track retrieval of positives whose total detections were modest.
    low_found = np.cumsum(low[order])
    # Use the first quarter of the pool for the proposal's normalized coverage area.
    quarter = ceil(len(order) / 4)
    # Empty rare sets give an undefined fraction, not an apparently perfect or zero score.
    area = mean(curve[1:quarter + 1]) / len(rare) if rare else None
    # Save all requested budget observations, including the full-pool ceiling.
    rows = {}
    # Use budgets common to all three ordering methods.
    for b in budgets:
        # Ranking precision denominates by the number of evaluated candidates.
        precision = float(found[b - 1] / b) if rare else None
        # Retrieval recall denominates by the number of actual positive candidates.
        recall = float(found[b - 1] / positive.sum()) if positive.any() else None
        # Preserve low-count retrieval as a count and a recall among all eligible positives.
        low_recall = float(low_found[b - 1] / low.sum()) if low.any() else None
        # A single row distinguishes fault coverage, positive patterns and unseen-fault discovery.
        rows[str(b)] = {"rare": curve[b], "total": total[b], "unobserved": unknown[b],
                        # Report classification retrieval alongside the distinct-fault endpoint.
                        "positive": int(found[b - 1]), "precision": precision, "recall": recall,
                        # Retain the retrospective lower-half stratum only for evaluation.
                        "low_positive": int(low_found[b - 1]), "low_recall": low_recall}
    # Include the total-coverage trade-off in the same normalized area units.
    return {"rare_area": area, "total_area": mean(total[1:quarter + 1]) / universe_size, "budgets": rows}, curve


# Summarize thirty shuffles of the same candidates without assigning them seed-zero timings.
def shuffle_summary(profiles):
    # Average only metrics that are defined on this population.
    def average(values):
        # All permutations of one pool have the same metric denominators.
        return mean(values) if values[0] is not None else None

    # Preserve mean rare/total coverage, retrieval and discovery figures at each budget.
    budgets = {}
    # Use every metric emitted by the single-order evaluator.
    for b, fields in profiles[0]["budgets"].items():
        # Gather the statistic from all thirty permutations without mixing rows across circuits.
        budgets[b] = {k: average([p["budgets"][b][k] for p in profiles]) for k in fields}
        # Preserve the observed random range on the main distinct-rare-fault endpoint.
        rare_counts = [p["budgets"][b]["rare"] for p in profiles]
        # The minimum and maximum describe permutation variation on these candidates.
        budgets[b]["rare_range"] = [min(rare_counts), max(rare_counts)]
    # Retain the random area distribution in seed order for paired interpretation.
    areas = [p["rare_area"] for p in profiles]
    # Avoid any inference that the thirty shuffles are thirty independent pools.
    return {"rare_area": average(areas), "rare_area_by_seed": areas,
            # Also summarize the possible trade-off in full-universe coverage.
            "total_area": average([p["total_area"] for p in profiles]), "budgets": budgets}


# Compute coverage, retrieval, sensitivity, and time on one locked outer candidate pool.
def evaluate(frozen, labels, maps, runs, rules, config):
    # Construction here is evaluator-only, after the four snapshots have been frozen.
    sets = [set(r["detected_faults"]) for r in labels]
    # Keep reference-unobserved faults separate for every sensitivity level.
    unseen = set(maps["unobserved"])
    # Record the positive-class support for the classifier's primary endpoint.
    primary = str(rules["primary_percent"])
    # Retain the original candidate budgets and the first-quarter area.
    budgets = config["report_budgets"]
    # Compute the full primary report, then rescore the same orders on secondary maps.
    results = {}
    # Secondary thresholds change only evaluation membership.
    for level, identifiers in maps["rare"].items():
        # Hold the denominator at all reference-defined rare faults, even if the pool misses some.
        rare = set(identifiers)
        # Obtain the binary relevance target from complete held-out detection sets.
        y = np.asarray([bool(s & rare) for s in sets])
        # Keep full scope at the primary threshold and compact prespecified sensitivity metrics.
        methods = {}
        # Score every frozen deployable method on the same held-out labels.
        for method, order in frozen["orders"].items():
            # The returned curve includes the empty prefix for correct first-passage times.
            metrics, curve = profile(order, sets, rare, unseen, maps["fault_count"], budgets)
            # Keep raw threshold times only for the primary endpoint.
            if level == primary:
                # Pair online costs to each method's actual simulated prefixes.
                metrics["online_seconds"] = {b: median(r[method]["online_seconds"][b] for r in runs) for b in budgets}
                # Record null for unattained or undefined rare-coverage targets.
                metrics["rare_targets"] = {p: ranking.target_cost(curve, runs, method, len(rare), p) if rare else None
                                          # Require whole-fault crossings of the full empirical rare set.
                                          for p in (50, 90, 100)}
            # Save every method independently of whether it beat a baseline.
            methods[method] = metrics
        # Summarize all baseline shuffles for this sensitivity threshold.
        profiles = [profile(order, sets, rare, unseen, maps["fault_count"], budgets)[0] for order in (frozen["random_orders"][str(s)] for s in config["random_order_seeds"])]
        # Preserve the retrospective lower-half positive denominator, including median ties.
        totals = np.asarray([len(s) for s in sets])
        # Distinguish an undefined target from zero positives in a nonempty set.
        outcome = {"rare_faults": len(rare), "positive_patterns": int(y.sum()) if rare else None,
                   # Record prevalence and low-total positives as classification baselines.
                   "prevalence": float(y.mean()) if rare else None, "median_total": float(np.median(totals)),
                   # These stratum labels are evaluator-only.
                   "low_positives": int(np.sum(y & (totals <= np.median(totals)))) if rare else None,
                   # Keep every metric and the non-timed random distribution.
                   "methods": methods, "random": shuffle_summary(profiles)}
        # Average precision uses actual predicted probabilities, respecting any ties.
        if level == primary and "rare_logistic" in frozen["orders"]:
            # Classifier average precision has no positive-class meaning if no positives exist.
            outcome["average_precision"] = float(average_precision_score(y, frozen["probabilities"])) if y.any() else None
        # Keep each threshold's result under its original percentage label.
        results[level] = outcome
    # Return empirical metrics separately for each of the three frozen definitions.
    return results


# Run the fixed three-family transfer experiment without consuming the final benchmark.
def main():
    # Verify study roles, baseline sources and sealed final-test membership.
    rules, prior, spec = reference.design()
    # Check the reference summary against the exact generating code and protocol.
    ref_path = "results/rare_reference_summary.json"
    # Read immutable frequency-derived groups, not candidate-derived rarity estimates.
    manifest = ranking.read_json(reference.ROOT / ref_path)
    # Check the complete set of inputs fingerprinted during reference acquisition.
    for path, digest in manifest["source_sha256"].items():
        # Refuse stale maps following simulator or reference-rule changes.
        if ranking.file_hash(reference.ROOT / path) != digest:
            # Identify the mismatched artifact before fitting.
            raise ValueError(f"Rarity reference dependency changed: {path}")
    # Reuse the original model and tie seeds and fixed evaluation budgets.
    config = ranking.read_json(reference.ROOT / spec["ranking_protocol"])
    # Load the independently published deterministic hashes of the paired evaluation labels.
    comparison = ranking.read_json(reference.ROOT / rules["paired"])
    # Each matrix is paired to a target local to the same circuit; no fault IDs enter model features.
    training, evaluation, preparation = {}, {}, {}
    # Use the established development families as the only circuit inputs.
    for name in rules["reference_seeds"]:
        # Check original netlist, semantic validation report and universe again.
        circuit, universe, _ = cross.checked_circuit(name, spec)
        # Recreate development inputs without depending on ignored training files.
        patterns = generate_patterns(len(circuit.inputs), spec["pool_size"], spec["training_seeds"][name])
        # Measure offline matrix preparation and training label acquisition.
        start = perf_counter()
        # Extract only the same 35 healthy-feature columns.
        x, _ = extract_matrix(circuit, patterns)
        # Generate full training labels under the independently validated simulator.
        rows = ranking.label_pool(circuit, patterns, universe)
        # Match every joined candidate by its full input vector and row ID.
        ids = ranking.identities(patterns)
        # Verify alignment explicitly even before consulting historical hashes.
        ranking.check_alignment(ids, rows)
        # Match against the deterministic original training population for this circuit.
        evidence = prior["preparation"][name]
        # Reject both altered features and altered labels.
        if ranking.digest(rows) != evidence["labels_sha256"] or ranking.matrix_hash(ids, x) != evidence["feature_csv_sha256"]:
            # Pairing requires the same candidate population and full labels as before.
            raise ValueError(f"Training evidence differs: {name}")
        # This map defines labels only when this circuit is an eligible training circuit.
        rare = set(manifest["circuits"][name]["rare"][str(rules["primary_percent"])])
        # Empty-map labels are undefined and must not be converted into negative targets.
        y = np.array([not rare.isdisjoint(r["detected_faults"]) for r in rows], dtype=int) if rare else None
        # Keep features and binary responses isolated by circuit.
        training[name] = x, y
        # Record the one-time development cost separately from online scoring.
        preparation[name] = perf_counter() - start
        # Generate the same held-out bit vectors as the published comparison.
        test = generate_patterns(len(circuit.inputs), spec["pool_size"], spec["evaluation_seeds"][name])
        # Only healthy inputs and circuit topology will be passed to the ranking methods.
        evaluation[name] = circuit, universe, test
    # Freeze every held-family ranking before reading or generating any evaluation labels.
    folds, fits = {}, {}
    # Use a single shared held-out fit for c499 and c1355.
    for fitting, held in cross.family_splits(spec["families"]):
        # Measure the complete fitting phase outside online timing.
        start = perf_counter()
        # Restrict the entire training interface to the families allowed in this fold.
        model, support = fit_fold(cross.subset(training, fitting), fitting, rules)
        # Keep elapsed fit time and support even when estimation is impossible.
        folds["+".join(held)] = {"training_families": fitting, "training_classes": support,
                                 # Record whether a transferable fitted scorer exists.
                                 "estimated": model is not None, "fit_seconds": perf_counter() - start}
        # Use the shared replay interface with the classifier's positive probability score.
        models = {"rare_logistic": model} if model is not None else {}
        # Use the same fitted model and tie seed for both members of a held pair.
        for name in held:
            # The ordering interface receives only circuit, input bits, model and seeds.
            circuit, _, patterns = evaluation[name]
            # Record all input identities and complete ordering permutations.
            frozen = {"candidates": ranking.identities(patterns), "orders": {}}
            # Preserve all thirty fixed random shuffles in seed order.
            frozen["random_orders"] = {s: ranking.random_order(len(patterns), s) for s in config["random_order_seeds"]}
            # Score baselines and any estimable logistic model without outer labels or rarity maps.
            for method in ["random", "diversity", *models]:
                # The existing helper charges the same online phases as the prior study.
                order, _, _, scores = paired.make_order(method, circuit, patterns, models, config["test_tie_seed"])
                # Freeze a complete permutation, preserving candidates with identical scores.
                frozen["orders"][method] = order
                # Store the full positive-probability vector in unranked input order.
                if scores is not None:
                    # Keep scores unrounded for later AP and rank checks.
                    frozen["probabilities"] = scores
            # Persist the pre-label evidence under this circuit's independent directory.
            folder = reference.BULK / name
            # Support using the versioned reference maps directly on a fresh checkout.
            folder.mkdir(parents=True, exist_ok=True)
            # Freeze the candidate identities, scores and permutations together.
            ranking.save_json(folder / "frozen.json", frozen)
            # Retain the fitted model for repeat scoring in all three timed replays.
            fits[name] = models
    # Evaluate only after every circuit snapshot exists.
    results = {}
    # Process each circuit on its own rare, total and reference-unobserved universes.
    for name, (circuit, universe, patterns) in evaluation.items():
        # Retrieve the actual pre-label snapshot for this circuit.
        folder = reference.BULK / name
        # Reopen frozen orders for verifying labels, scores and replay identity.
        frozen = ranking.read_json(folder / "frozen.json")
        # Time evaluation-only ground truth separately.
        start = perf_counter()
        # Acquire current complete held-out detections, independent of every ordering.
        labels = ranking.label_pool(circuit, patterns, universe)
        # Save evaluation-only labeling cost, excluding later fingerprint and replay checks.
        labeling = perf_counter() - start
        # Match candidate identities before calculating any performance statistic.
        ranking.check_alignment(frozen["candidates"], labels)
        # Verify every new label against the deterministic paired prior experiment.
        if ranking.digest(labels) != comparison["circuits"][name]["labels_sha256"]:
            # Fail closed if any held-out candidate or fault changed.
            raise ValueError(f"Unmatched held-out labels: {name}")
        # Measure real full-set-checked replays with diversity costs charged incrementally.
        runs = paired.replay(circuit, patterns, fits[name], frozen, labels, config)
        # Save the raw labels and all online components so every measured prefix is auditable.
        ranking.save_json(folder / "evaluation.json", {"labels": labels, "replays": runs})
        # Use evaluator-only held-circuit rarity definitions to score the already frozen ranks.
        metrics = evaluate(frozen, labels, manifest["circuits"][name], runs, rules, config)
        # Bind both the deterministic rankings and the variable raw measurements to this run.
        hashes = {p: ranking.file_hash(folder / p) for p in ("frozen.json", "evaluation.json")}
        # Keep offline evaluation costs separate from online method comparisons.
        results[name] = {"thresholds": metrics, "evaluation_labeling_seconds": labeling, "bulk_sha256": hashes}
        # Report progress after every complete replay and label fingerprint has passed.
        print(f"Verified rare coverage and {len(runs)} replays per method on {name}.", flush=True)
    # Bind summaries to the complete paired comparison, new sources and fixed rarity maps.
    paths = [reference.PROTOCOL, ref_path, rules["baseline"], rules["paired"], "scripts/build_rare_reference.py",
             # Include executable code for the classifier, metrics and timed input diversity.
             "scripts/run_rare_faults.py", "scripts/run_diversity_fraction.py"]
    # Include both historical and new scientific dependencies in the output fingerprint.
    sources = prior["source_sha256"] | {p: ranking.file_hash(reference.ROOT / p) for p in paths}
    # Record measured runtime context and software versions.
    environment = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                   # Match the single-thread numerical scope of the previous ranking comparisons.
                   "sklearn": sklearn.__version__, "threadpool_limit": 1}
    # Publish compact primary and sensitivity metrics only when all replays have succeeded.
    report = {"protocol": rules, "environment": environment, "source_sha256": sources, "folds": folds,
              # Include offline preparation time as well as on-pool evaluation evidence.
              "training_preparation_seconds": preparation, "circuits": results}
    # Store all results in a versioned report while bulk detection sets stay regenerable.
    ranking.save_json(reference.ROOT / "results/rare_fault_summary.json", report)


# Use the same single-thread configuration as the paired runtime baselines.
if __name__ == "__main__":
    # Limit numerical library thread pools consistently across model fits and replays.
    with threadpool_limits(limits=1):
        # Run the complete transfer and evaluation experiment.
        main()
