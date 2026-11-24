"""Run paired development diagnostics, then fit and freeze the three final pipelines."""

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import build_rare_reference as reference
import joblib
import numpy as np
import run_cross_circuit as cross
import run_diversity_fraction as fraction
import run_ranking_experiment as ranking
import run_rare_faults as rare
import sklearn
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from dft_effectiveness.coverage import cumulative_coverage
from dft_effectiveness.frozen_ranking import columns, feature_matrix, load_frozen, scores
from dft_effectiveness.ranking import generate_patterns, ranked_order, require_disjoint

# Keep the final protocol separate from the already published development results.
PROTOCOL = "configs/c1908_final_v1.json"
# Publish small fitted pipelines and compact development evidence together.
DESTINATION = reference.ROOT / "results/c1908_freeze_v1"


# Keep each circuit and candidate partition separate through the development checks.
@dataclass
# Fault identities have meaning only inside the originating circuit.
class Pool:
    # Store input-only and full matrices in their canonical feature order.
    matrices: dict
    # Full per-row detection sets support both fraction targets and coverage.
    detected: list
    # Intersections with the independent rare set define the binary classification labels.
    hits: list
    # Always retain the complete modeled universe for total coverage.
    fault_count: int
    # Count all independent-reference rare faults, including those missed in this pool.
    rare_count: int


# Reconstruct exact development populations, matrices and labels from checked sources.
def prepare(spec, baseline, paired, maps):
    # Candidate rows from one partition must never enter another by accidental overlap.
    occupied = set()
    # Hold separate original training and evaluation partitions for every circuit.
    data = {"training": {}, "evaluation": {}}
    # Record identities, matrix fingerprints and genuine extraction costs.
    evidence = {}
    # Open only circuit names accepted by the development-family guard.
    checked = {n: cross.checked_circuit(n, spec) for family in spec["families"] for n in family}
    # Protect every independent simulator-validation vector before generating any partition.
    for _, _, validation in checked.values():
        # Same-width circuits can share the validation extremes.
        occupied.update(validation)
    # Reuse the validated circuit objects and unchanged fault universes.
    for name, (circuit, universe, _) in checked.items():
        # Take rare identities only from the independent and fingerprinted reference study.
        rare_ids = set(maps[name]["rare"]["0.5"])
        # Save separately named partitions for later audits and refits.
        evidence[name] = {}
        # Regenerate both partitions using only the existing development generator settings.
        for part, seed_key in (("training", "training_seeds"), ("evaluation", "evaluation_seeds")):
            # Derive the ordered candidates from the original published seed.
            bits = generate_patterns(len(circuit.inputs), spec["pool_size"], spec[seed_key][name])
            # Check actual input vectors before any possible train/evaluation join.
            require_disjoint(occupied, bits)
            # Reserve these vectors against all later development partitions.
            occupied.update(bits)
            # Generate both feature sets using their real standalone extraction paths.
            matrices, timings = {}, {}
            # Repeat each held-out feature measurement three times in alternating order.
            for repeat in range(3 if part == "evaluation" else 1):
                # Alternation reduces any systematic first-method timing effect.
                for mode in (("input", "full") if repeat % 2 == 0 else ("full", "input")):
                    # Measure the work to produce a ready-to-score matrix for this representation.
                    start = perf_counter()
                    # Full extraction includes topology and healthy logic; input-only reads just the bits.
                    matrices[mode] = feature_matrix(mode, circuit, bits)
                    # Exclude fingerprinting, labels and model fitting from extraction cost.
                    timings.setdefault(mode, []).append(perf_counter() - start)
            # Check that the direct input-only extractor matches the corresponding full column exactly.
            np.testing.assert_array_equal(matrices["input"][:, 0], matrices["full"][:, columns("full").index("input_one_fraction")])
            # Measure this offline audit of the already available development labels.
            start = perf_counter()
            # Prepare complete, order-independent labels only for these development inputs.
            rows = ranking.label_pool(circuit, bits, universe)
            # Separate offline ground-truth acquisition from feature extraction and model fitting.
            label_seconds = perf_counter() - start
            # Check both candidate sequence and full bit strings at the feature/label join.
            ids = ranking.identities(bits)
            # Validate each labeled row's original identity.
            ranking.check_alignment(ids, rows)
            # Use audited training and evaluation fingerprints from their respective earlier studies.
            expected = baseline["preparation"][name] if part == "training" else paired["circuits"][name]
            # Compute the deterministic canonical full-feature fingerprint.
            matrix_hash = ranking.matrix_hash(ids, matrices["full"])
            # Fail before fitting if the complete labels differ from the paired studies.
            if ranking.digest(rows) != expected["labels_sha256"]:
                # A different candidate or detection set would invalidate the comparison.
                raise ValueError(f"Changed {part} labels on {name}")
            # Check the historical full-feature evidence wherever available.
            if part == "training" and matrix_hash != expected["feature_csv_sha256"]:
                # Refuse to train on changed features even when labels agree.
                raise ValueError(f"Changed training matrix on {name}")
            # Keep sets isolated within one circuit, independent of any ranking.
            detections = [set(row["detected_faults"]) for row in rows]
            # Intersect only after matching the development row identities.
            hits = [detected & rare_ids for detected in detections]
            # Store the aligned training or evaluation partition.
            data[part][name] = Pool(matrices, detections, hits, len(universe), len(rare_ids))
            # Fingerprint identities and labels independently of wall-clock measurements.
            evidence[name][part] = {"ids_sha256": ranking.digest(ids), "labels_sha256": expected["labels_sha256"],
                                    # Report full schema, actual preparation costs and positive support.
                                    "matrix_sha256": matrix_hash, "extraction_seconds": timings, "rows": len(rows),
                                    # Keep the separately measured cost of rechecking these labels.
                                    "label_replay_seconds": label_seconds,
                                    # Count known rare-positive candidates without changing the data distribution.
                                    "rare_positives": sum(map(bool, hits))}
    # Both partitions are available for final refit only after held-family comparisons.
    return data, evidence


# Construct paired row permutations without exchanging labels between circuits.
def label_order(size, seed, name):
    # Identity preserves original features and labels in the true-label arm.
    order = list(range(size))
    # Include the circuit name in the deterministic seed so paired implementations shuffle separately.
    if seed is not None:
        # Shuffle a fresh list without consuming any candidate, tie or model RNG state.
        random.Random(f"{seed}/{name}").shuffle(order)
    # Use the same row permutation across models, feature sets and both responses.
    return order


# Prepare training objects from explicitly eligible circuits and the chosen label condition.
def training_views(data, mode, seed=None):
    # Keep per-circuit fault denominators attached to all fraction labels.
    regression, classification = {}, {}
    # Each permutation is local to this training circuit.
    for name, pool in data.items():
        # Move whole label rows together without changing any feature row.
        order = label_order(len(pool.detected), seed, name)
        # Reorder full detection sets for internal consistency of training views.
        detected = [pool.detected[i] for i in order]
        # Counts and rare hits follow that same row permutation.
        counts = np.array([len(s) for s in detected])
        # Expose only the requested feature columns to either fitting pipeline.
        matrix = pool.matrices[mode]
        # Preserve original universe sizes, including undetected faults.
        regression[name] = cross.TrainingPool(matrix, counts, detected, pool.fault_count)
        # Use the existing support and empty-map handling for the classifier.
        target = np.array([bool(pool.hits[i]) for i in order], dtype=int) if pool.rare_count else None
        # Bind binary responses to the unchanged feature rows.
        classification[name] = matrix, target
    # Return only the data required by the eligible training models.
    return regression, classification


# Fit all prespecified methods with identical settings across true and shuffled labels.
def fit_models(views, selected, families, config, rare_rules):
    # Fit a scaled, training-only pipeline for each fraction regressor.
    models = {m: fraction.fit_model(m, s, views[0], config["model_seed"]) for m, s in selected.items()}
    # Keep the original per-family support requirement and fixed balanced classifier.
    classifier, _ = rare.fit_fold(views[1], families, rare_rules)
    # All development folds have sufficient support, which each shuffle must preserve.
    if classifier is None:
        # A missing class would invalidate the paired comparison and final artifact set.
        raise ValueError("Insufficient development support for the rare classifier")
    # Store only the sklearn pipeline so the persisted model can load outside the script.
    models["rare_logistic"] = classifier.model
    # Return real fitted transformations and estimators.
    return models


# Compute distinct coverage against true held-out sets in candidate order.
def coverage(pool, order):
    # Accumulate distinct faults only through the last prefix needed by the diagnostic.
    total = cumulative_coverage(pool.detected, order[:250])
    # Count rare fault identities independently of total hits or positive patterns.
    rare_curve = cumulative_coverage(pool.hits, order[:250])
    # Record normalized areas and distinct counts at the fixed budget of fifty.
    return {"total_area": mean(total[1:]) / pool.fault_count, "rare_area": mean(rare_curve[1:]) / pool.rare_count,
            # Keep counts as integers so rankings can be compared directly to the earlier reports.
            "total_at_50": total[50], "rare_at_50": rare_curve[50]}


# Evaluate only fixed predictions against untouched labels from the held-out family.
def evaluate(model, method, mode, pool, tie):
    # Calculate model output without handing the scorer any labels or rarity map.
    values = scores(model, method, pool.matrices[mode])
    # Compute a full deterministic permutation before consulting outcomes.
    order = ranked_order(values, tie)
    # Evaluate both coverage objectives on this same frozen order.
    metrics = coverage(pool, order)
    # Store a deterministic fingerprint of the actual candidate permutation.
    metrics["order_sha256"] = ranking.digest(order)
    # Classification uses the true unshuffled positive indicator.
    if method == "rare_logistic":
        # Count each positive pattern once regardless of how many different rare faults it hits.
        y = np.array([bool(s) for s in pool.hits])
        # AP measures retrieval relative to the unchanged population prevalence.
        metrics["ap"] = float(average_precision_score(y, values)) if y.any() else None
    # Evaluate regression quality separately from cumulative distinct coverage.
    else:
        # Use the validated circuit-local denominator for every fraction.
        truth = np.array([len(s) / pool.fault_count for s in pool.detected])
        # Clip only for fraction error; ranking uses unrounded raw predictions.
        metrics["mae"] = float(np.mean(abs(np.clip(values, 0, 1) - truth)))
        # Constant-score permutations have no defined Spearman correlation.
        metrics["spearman"] = float(spearmanr(truth, values).statistic) if np.ptp(values) and np.ptp(truth) else None
    # Return scalar diagnostics and the ordering fingerprint, not thousands of redundant rows.
    return metrics


# Run the same held-family experiment for both feature sets and all label permutations.
def compare(data, families, cfg, rules, pct, rare_rules):
    # Record the outer split and eligible inner-selected settings for each representation.
    folds, circuits = {}, {name: {} for name in data["evaluation"]}
    # No model is fitted to members of its outer evaluation family.
    for fitting, held in cross.family_splits(families):
        # Create a training-only subset containing exactly the permitted whole families.
        eligible = cross.subset(data["training"], fitting)
        # Save the true inner-selected parameters used unchanged for the shuffle controls.
        fold = {"training_families": fitting, "selected": {}}
        # Each representation gets its own nested selection under the same rule.
        for mode in rules["feature_modes"]:
            # The inner search uses only true training labels in the eligible families.
            views = training_views(eligible, mode)
            # Reuse the existing coverage-first tie rule and fraction grids.
            selected, _ = fraction.tune(views[0], fitting, cfg, pct)
            # Archive settings before any held-out scoring.
            fold["selected"][mode] = selected
            # Refit the same configuration on true labels and ten paired shuffle replicates.
            for seed in [None, *rules["shuffle_seeds"]]:
                # All transformations and weights are learned anew on this fold's fitting side.
                models = fit_models(views if seed is None else training_views(eligible, mode, seed), selected, fitting, cfg, rare_rules)
                # Evaluate both members of a held-out pair using the identical fitted pipeline.
                for name in held:
                    # Use only the held circuit's original evaluation partition for these metrics.
                    pool = data["evaluation"][name]
                    # Keep controls in seed order so each permutation can be independently checked.
                    by_mode = circuits[name].setdefault(mode, {})
                    # Register each method's two label conditions separately.
                    for method, model in models.items():
                        # Obtain the actual held-out prediction and coverage scores.
                        result = evaluate(model, method, mode, pool, cfg["test_tie_seed"])
                        # Distinguish true predictions from each named permutation replicate.
                        by_mode.setdefault(method, {})["true" if seed is None else str(seed)] = result
        # Attach the nested fitting boundary to this exact outer family.
        folds["+".join(held)] = fold
    # Compute random ordering on the identical four pools for comparison.
    for name, pool in data["evaluation"].items():
        # Preserve seed-level coverage so permutation ranges can also be reconstructed.
        circuits[name]["random"] = [coverage(pool, ranking.random_order(len(pool.detected), s)) for s in cfg["random_order_seeds"]]
    # Return all observed outcomes without discarding weak models or shuffle replicates.
    return folds, circuits


# Average equally within each family and then give each family the same weight.
def family_mean(values, families):
    # The related c499 and c1355 implementations together receive one vote.
    return mean(mean(values[name] for name in family) for family in families)


# Use only the prespecified, true-label held-family coverage endpoint for feature choice.
def choose_modes(circuits, families, modes):
    # Store each candidate score beside the selected representation.
    choices = {}
    # Distinguish the primary total-effectiveness models from the rare-fault classifier.
    for method in ("ridge", "tree", "rare_logistic"):
        # Each method's tuning objective is defined before inspecting development comparisons.
        field = "rare_area" if method == "rare_logistic" else "total_area"
        # Compute one equally family-weighted coverage area per feature representation.
        areas = {mode: family_mean({n: d[mode][method]["true"][field] for n, d in circuits.items()}, families) for mode in modes}
        # Input comes first in the declared order, resolving an exact tie.
        choices[method] = {"mode": max(modes, key=areas.__getitem__), "areas": areas, "endpoint": field}
    # These settings may no longer change after the model freeze.
    return choices


# Check the true full-feature arm against the published development experiments.
def verify_baseline(circuits, folds, paired, rare_report):
    # Identical training data and feature columns must reproduce every earlier inner winner.
    for group, fold in folds.items():
        # Check configuration identity as well as selected performance metrics.
        if fold["selected"]["full"] != paired["folds"][group]["selected"]:
            # A changed training or selection procedure would confound the ablation.
            raise ValueError(f"Full-feature hyperparameters changed in {group}")
    # Check each held circuit independently, including both members of the paired family.
    for name, result in circuits.items():
        # Compare both normalized regressors against their published inference results.
        for method in ("ridge", "tree"):
            # Read the true-label full-feature outcome of the current execution.
            actual = result["full"][method]["true"]
            # Retrieve the earlier results on these identical evaluation candidates.
            old = paired["circuits"][name]["methods"][method]
            # Check both selection utility and prediction error independently of fit timings.
            np.testing.assert_allclose([actual["total_at_50"], actual["mae"]], [old["budgets"]["50"]["faults"], old["fraction_mae"]])
        # Match the original rare classifier's average precision and first-quarter coverage.
        old = rare_report["circuits"][name]["thresholds"]["0.5"]
        # Locate the full representation before any final feature choice.
        actual = result["full"]["rare_logistic"]["true"]
        # Check two separate endpoints on the unmodified positive labels.
        np.testing.assert_allclose([actual["ap"], actual["rare_area"]], [old["average_precision"], old["methods"]["rare_logistic"]["rare_area"]])


# Combine the two audited development partitions only after the outer comparison is finished.
def merge_partitions(data):
    # Keep every circuit's namespace and denominator separate in the pooled final fits.
    merged = {}
    # Use the published training rows first, followed by that circuit's evaluation rows.
    for name, train in data["training"].items():
        # Recover the matching second partition by circuit identity.
        other = data["evaluation"][name]
        # Concatenate the same feature columns and row order as the labels below.
        matrices = {m: np.concatenate([x, other.matrices[m]]) for m, x in train.matrices.items()}
        # Preserve per-circuit detection sets, binary responses and denominators.
        merged[name] = Pool(matrices, train.detected + other.detected, train.hits + other.hits, train.fault_count, train.rare_count)
    # The final estimators can now use every development candidate once.
    return merged


# Build the verified model bundle in an empty staging directory.
def build(directory):
    # Enforce the historical four-circuit membership and check all original dependencies.
    rare_rules, baseline, spec = reference.design()
    # Read the new protocol without consulting or generating any final-circuit inputs.
    protocol = ranking.read_json(reference.ROOT / PROTOCOL)
    # Refuse unexpected development membership before opening any benchmark inputs.
    if protocol["development_families"] != spec["families"] or protocol["final_circuit"] != spec["reserved_final"]:
        # The scorer and development experiment must agree on which circuit stays sealed.
        raise ValueError("Final and development circuit roles disagree")
    # Use the original development budgets and seeds for an exact paired comparison.
    cfg = ranking.read_json(reference.ROOT / spec["ranking_protocol"])
    # Check the final tie seed against the development priority used to compare feature modes.
    if (protocol["tie_seed"], protocol["model_seed"]) != (cfg["test_tie_seed"], cfg["model_seed"]):
        # An unrecorded seed change would alter deterministic ties and tree fits.
        raise ValueError("Frozen and development ranking seeds disagree")
    # Include every source and result used to construct the diagnostic comparison.
    dependencies = [PROTOCOL, "requirements-lock.txt", "results/rare_fault_summary.json", fraction.PROTOCOL,
                    # Include the frozen feature, model, reference and experiment definitions.
                    "src/dft_effectiveness/frozen_ranking.py", "scripts/freeze_development_models.py"]
    # Bind the complete transitive dependency list from the earlier three scientific studies.
    rare_report = ranking.read_json(reference.ROOT / "results/rare_fault_summary.json")
    # Recompute all recorded source hashes before consulting candidate or reference data.
    for path, digest in rare_report["source_sha256"].items():
        # Refuse stale or manually edited training evidence.
        if ranking.file_hash(reference.ROOT / path) != digest:
            # Identify the dependency responsible for any historical mismatch.
            raise ValueError(f"Historical evidence has changed: {path}")
    # Read the independent rare sets without opening the reserved circuit.
    maps = ranking.read_json(reference.ROOT / "results/rare_reference_summary.json")["circuits"]
    # Read the normalized ridge/tree study for exact paired provenance checks.
    paired = ranking.read_json(reference.ROOT / rare_rules["paired"])
    # Bring the full fixed regression grids and early coverage rule into this comparison.
    pct = ranking.read_json(reference.ROOT / fraction.PROTOCOL)
    # Hash each new source as well as the validated historical dependency chain.
    sources = rare_report["source_sha256"] | paired["source_sha256"] | {p: ranking.file_hash(reference.ROOT / p) for p in dependencies}
    # Verify paired-only dependencies as well, such as the normalized-regression protocol.
    for path, digest in paired["source_sha256"].items():
        # Abort before fitting if the older evidence reports different source bytes.
        if ranking.file_hash(reference.ROOT / path) != digest:
            # Report exactly which paired check failed.
            raise ValueError(f"Paired evidence has changed: {path}")
    # Regenerate the original 8,000 candidates and verify their feature/label pairing.
    data, evidence = prepare(spec, baseline, paired, maps)
    # Read the diagnostic rules and preserve the paired family as a single unit.
    rules, families = protocol["diagnostics"], spec["families"]
    # Run both feature arms and all paired shuffle controls on the held families.
    folds, circuits = compare(data, families, cfg, rules, pct, rare_rules)
    # Validate that the earlier full-feature experiments are recovered before selecting anything.
    verify_baseline(circuits, folds, paired, rare_report)
    # Select the feature representation using only the real-label outer comparisons.
    choices = choose_modes(circuits, families, rules["feature_modes"])
    # Save the full per-circuit, per-seed evidence and exact development provenance.
    diagnostics = {"preparation": evidence, "outer_folds": folds, "circuits": circuits, "choices": choices}
    # Keep final tuning evidence separate from the held-out model comparisons.
    diagnostics["final_tuning"] = {}
    # Record the separate cost of final hyperparameter selection for each winning feature mode.
    diagnostics["final_tuning_seconds"] = {}
    # The final fits can now include all four development circuits and both partitions.
    merged = merge_partitions(data)
    # Store immutable model metadata beside the fitted pipelines themselves.
    models = {}
    # Final tuning remains on the original training partitions using grouped validation.
    for mode in dict.fromkeys(choice["mode"] for choice in choices.values()):
        # Time development-only parameter selection separately from the final model fits.
        start = perf_counter()
        # Select final penalties and depths across all three equally weighted families.
        selected, trials = fraction.tune(training_views(data["training"], mode)[0], families, cfg, pct)
        # End the offline tuning timer before any model is refitted.
        diagnostics["final_tuning_seconds"][mode] = perf_counter() - start
        # Include every setting's validation evidence so the winner can be independently checked.
        diagnostics["final_tuning"][mode] = trials
        # Keep only regressors whose selected representation matches this final fit.
        settings = {m: s for m, s in selected.items() if choices[m]["mode"] == mode}
        # Construct original, unshuffled targets on all 8,000 aligned development rows.
        regression, binary = training_views(merged, mode)
        # Store each fitted model and its separate one-time training cost.
        fitted, fit_seconds = {}, {}
        # Time each chosen fraction regressor on the final pooled training rows.
        for method, setting in settings.items():
            # Include training-only masking and scaling in the refit time.
            start = perf_counter()
            # Refit the complete pipeline using original labels.
            fitted[method] = fraction.fit_model(method, setting, regression, cfg["model_seed"])
            # Exclude serialization and checks from this offline training measurement.
            fit_seconds[method] = perf_counter() - start
        # Fit the classifier exactly once with the selected representation.
        if choices["rare_logistic"]["mode"] == mode:
            # Measure the classifier fit independently of feature extraction and label acquisition.
            start = perf_counter()
            # Keep balanced weights and the positive target tied to the independent rare maps.
            classifier, _ = rare.fit_fold(binary, families, rare_rules)
            # Include support checks, learned transforms and fitting in the offline measurement.
            fit_seconds["rare_logistic"] = perf_counter() - start
            # Fail explicitly rather than publishing an incomplete release.
            if classifier is None:
                # An unseen target circuit cannot be used to resolve missing development support.
                raise ValueError("Final classifier has insufficient development class support")
            # Persist a standard sklearn pipeline to make it directly reusable.
            fitted["rare_logistic"] = classifier.model
            # Retain the fixed classifier settings alongside the selected regressors' parameters.
            settings["rare_logistic"] = rare_rules["classifier"]
        # Publish fitted numeric state and verify it against scores from the in-memory models.
        for method, model in fitted.items():
            # Use a portable relative artifact name within the versioned bundle.
            file = f"{method}.joblib"
            # Serialize only the fitted standard sklearn pipeline in the pinned local environment.
            joblib.dump(model, directory / file, compress=3, protocol=5)
            # Score all development rows in original pool order before persistence verification.
            predictions = {n: scores(model, method, p.matrices[mode]).tolist() for n, p in merged.items()}
            # Store enough metadata to reject damaged artifacts and to reconstruct the final ranks.
            models[method] = {"mode": mode, "columns": columns(mode), "settings": settings[method], "file": file,
                              # Provide the one-time full-training cost for future break-even accounting.
                              "refit_seconds": fit_seconds[method],
                              # Persist every pipeline's exact bytes and pre-serialization output fingerprints.
                              "sha256": ranking.file_hash(directory / file), "scores_sha256": {n: ranking.digest(v) for n, v in predictions.items()}}
    # Write deterministic settings and outcome fingerprints separately from timing-heavy evidence.
    ranking.save_json(directory / "development.json", diagnostics)
    # Publish the source lineage, exact validated software versions, and final row counts.
    manifest = {"protocol": PROTOCOL, "tie_seed": cfg["test_tie_seed"], "models": models, "source_sha256": sources,
                # Bind the full diagnostics including extraction timing samples to this release.
                "development_sha256": ranking.file_hash(directory / "development.json"), "sklearn": sklearn.__version__,
                # Record the library versions needed to load the trusted fitted artifacts.
                "numpy": np.__version__, "joblib": joblib.__version__, "training_rows": {n: len(p.detected) for n, p in merged.items()}}
    # Write the manifest only after all three fitted artifacts exist.
    ranking.save_json(directory / "manifest.json", manifest)
    # Reload each artifact through the real deployment loader and verify every development score.
    for method, record in models.items():
        # Check bytes, schema and tie seed using the same loader future scoring will use.
        restored, mode, tie = load_frozen(directory, method)
        # Visit the four circuits independently, preserving row order for exact digests.
        for name, pool in merged.items():
            # Repeat positive-probability or raw fraction scoring on the loaded state.
            fingerprint = ranking.digest(scores(restored, method, pool.matrices[mode]).tolist())
            # Compare the complete unrounded prediction vectors, including any exact ties.
            if fingerprint != record["scores_sha256"][name] or tie != protocol["tie_seed"]:
                # Reject a bundle that cannot reproduce the pre-serialization scores.
                raise ValueError(f"Reload changed {method} outputs on {name}")


# Publish completed bundles atomically, preserving existing freezes during reproduction.
def main():
    # Expose an alternate output directory for independent re-runs of the entire experiment.
    parser = argparse.ArgumentParser(description=__doc__)
    # The default path names the first published freeze.
    parser.add_argument("--output", type=Path, default=DESTINATION)
    # Read only an output path; the circuit and protocol cannot be overridden here.
    target = parser.parse_args().output.resolve()
    # Refuse to replace any existing fitted bundle.
    if target.exists():
        # Reproduction uses an unused output path to preserve prior fitted bytes and measurements.
        parser.error("Output exists. Choose a new directory with --output to reproduce the freeze.")
    # Prepare a sibling staging directory so publication can use a single rename.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Clean up any partial bundle automatically if a provenance or scientific check fails.
    with TemporaryDirectory(dir=target.parent) as staging:
        # Limit numerical thread counts to the original aligned comparison environment.
        with threadpool_limits(limits=1):
            # Perform training, checks and round-trip score verification on the staging files.
            build(Path(staging))
        # Make the entire checked bundle visible together.
        Path(staging).rename(target)
    # Report success only after the verified artifacts have reached their destination.
    print(f"Verified development diagnostics and three fitted models in {target}", flush=True)


# Allow imports for independent tests without executing the experiment.
if __name__ == "__main__":
    # Run only the development comparison and model freeze.
    main()
