"""Summarize sealed c1908 orders and independently timed simulations at the frozen endpoints."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import run_c1908 as study
import run_ranking_experiment as ranking
from build_rare_reference import wilson
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

# The small published summary is kept separate from per-pattern traces.
RESULT = study.ROOT / "results/c1908_final_summary.json"


# Summarize permutations or independent pools while preserving undefined denominators.
def distribution(values):
    # Use undefined for an empty rare universe or an absent positive stratum.
    if any(v is None for v in values):
        # Avoid silently excluding a pool from an aggregate.
        return None
    # Means weight the supplied units equally and ranges show their actual spread.
    return {"mean": mean(values), "min": min(values), "max": max(values)}


# Reconstruct independent fault frequencies from complete evaluator-only reference masks.
def reference_groups(raw, cfg):
    # Keep the dictionary in the sorted order used by the acquisition bit masks.
    ids = raw["ids"]
    # Evaluate the independent sample exactly once per fault, keeping zeros in the denominator.
    width = (len(ids) + 7) // 8
    # Decode the stored arbitrary-width masks to an unambiguous little-endian representation.
    packed = b"".join(int(m, 16).to_bytes(width, "little") for m in raw["masks"])
    # Expand bit zero to the first sorted fault ID and discard only unused high padding bits.
    flags = np.unpackbits(np.frombuffer(packed, dtype=np.uint8).reshape(-1, width), axis=1, bitorder="little")
    # Reject incomplete or out-of-universe reference evidence.
    if len(flags) != cfg["size"] or flags[:, len(ids):].any():
        # Refuse to estimate rarity from a different sample.
        raise ValueError("Invalid final reference masks")
    # Count independent Bernoulli detections for every validated fault.
    counts = flags[:, :len(ids)].sum(axis=0).tolist()
    # Keep faults never observed in their own group, outside all rarity targets.
    unseen = sum(1 << i for i, n in enumerate(counts) if n == 0)
    # Build primary and both sensitivity masks with inclusive integer cutoffs.
    groups = {}
    # Use the frozen primary range first, followed by the two prespecified alternatives.
    for lo, hi in [cfg["primary_observations"], *cfg["sensitivity_observations"]]:
        # Assign a unique key based on the inclusive upper count.
        groups[str(hi)] = sum(1 << i for i, n in enumerate(counts) if lo <= n <= hi)
    # Bind every empirical frequency to uncertainty under the uniform reference distribution.
    histogram = {k: {"faults": v, "wilson95": wilson(k, len(flags))} for k, v in sorted(Counter(counts).items())}
    # The validated ID list identifies each entry in the published per-fault count vector.
    report = {"size": len(flags), "counts_in_sorted_fault_id_order": counts, "histogram": histogram,
              # Keep group sizes and the offline wall/CPU time separate from all timed methods.
              "rare_counts": {k: g.bit_count() for k, g in groups.items()}, "unobserved": unseen.bit_count(), "seconds": raw["seconds"]}
    # Return both the retrospective masks and their auditable sample evidence.
    return groups, unseen, report


# Reconstruct all prefixes for one method on both clocks from separate raw component costs.
def prefix_times(record):
    # Sum only fixed operations performed before the first simulated candidate.
    initial = np.sum(list(record["fixed"].values()), axis=0)
    # One measured detector duration belongs to each position in the actual order.
    increments = np.asarray(record["simulation"], dtype=float)
    # Charge incremental Hamming decisions only when the corresponding prefix is requested.
    if record["selection"]:
        # Align every selector decision to the same-position simulator call.
        increments = increments + np.asarray(record["selection"])
    # Return an explicitly indexed empty prefix followed by all nonempty prefix costs.
    return np.vstack([np.zeros(2), initial + np.cumsum(increments, axis=0)])


# Calculate the complete coverage curves and the candidate-retrieval counts at each budget.
def profile(order, masks, rare, unseen, universe, budgets):
    # Each input may cover multiple rare faults and may overlap previous selected inputs.
    union, pos, low = 0, 0, 0
    # The retrospective lower-total stratum includes every tie at the median count.
    median_total = np.median([m.bit_count() for m in masks])
    # Positive row indicators depend on this evaluator rarity definition alone.
    positive = [bool(m & rare) for m in masks]
    # Count modest-total rare positives using all candidates, independent of their order.
    modest = [p and m.bit_count() <= median_total for m, p in zip(masks, positive, strict=True)]
    # Convert NumPy comparison results to ordinary integer denominators.
    positives, modest_count = sum(positive), int(sum(modest))
    # Store distinct total and rare counts from prefix zero through the full pool.
    total_curve, rare_curve, rows = [0], [0], {}
    # Traverse only the supplied pre-label order.
    for k, i in enumerate(order, 1):
        # Bitwise union counts each detected fault once across the prefix.
        union |= masks[i]
        # Record full-universe coverage without removing reference-unobserved faults.
        total_curve.append(union.bit_count())
        # Record coverage over this complete independently defined rare set.
        rare_curve.append((union & rare).bit_count())
        # Count retrieved positive patterns separately from unique detected rare faults.
        pos += positive[i]
        # Track the subset at or below the median total count.
        low += int(modest[i])
        # Preserve all requested budget observations in the same units as development.
        if k in budgets:
            # Mark rates with empty denominators as undefined.
            rows[str(k)] = {"total": total_curve[k], "rare": rare_curve[k], "unobserved": (union & unseen).bit_count(),
                            # Calculate precision, recall and lower-total-positive retrieval at the fixed prefix.
                            "positives": pos, "precision": pos / k if rare else None, "recall": pos / positives if positives else None,
                            # Preserve the actual low-count observations alongside their within-stratum recall.
                            "low_positives": low, "low_recall": low / modest_count if modest_count else None}
    # The first-quarter average includes prefixes one through 250, excluding the empty prefix.
    stop = (len(order) + 3) // 4
    # Normalize total and rare areas by the actual modeled and rare universes.
    metrics = {"total_area": mean(total_curve[1:stop + 1]) / universe, "budgets": rows,
               # Keep an empty rare denominator distinct from an actual zero-coverage result.
               "rare_area": mean(rare_curve[1:stop + 1]) / rare.bit_count() if rare else None}
    # Return all curves for exact first passage, and the actual population of positive patterns.
    return metrics, total_curve, rare_curve


# Return the first whole-fault crossing and both paired median times where available.
def crossing(curve, percent, denominator, absolute_denominator, times=None):
    # An empty rarity universe has no meaningful stopping fraction.
    if not denominator:
        # Undefined targets remain visible alongside unreachable targets.
        return None
    # Use integer arithmetic to round the target upward to a whole distinct fault.
    goal = (percent * denominator + 99) // 100
    # Binary search a nondecreasing cumulative curve, including its empty prefix.
    k = int(np.searchsorted(curve, goal))
    # Do not claim a runtime for a target that the pool never reaches.
    if k == len(curve):
        # Preserve the missed target explicitly in JSON.
        return None
    # Record actual absolute coverage, including any overshoot on the crossing pattern.
    result = {"patterns": k, "faults": curve[k], "absolute_fraction": curve[k] / absolute_denominator}
    # Only attach real measured times for the order actually replayed.
    if times is not None:
        # Median over three total deployment costs for this exact prefix.
        result["seconds"] = np.median(times[:, k, :], axis=0).tolist()
    # Keep the crossing independent of any precomputed averaged random curve.
    return result


# Score all random seeds and both baselines for one reference definition on a single pool.
def evaluate_level(frozen, masks, rare_mask, unseen, universe, cfg, traces, primary):
    # All methods use the same positive labels, stratum denominator and budgets.
    budgets = cfg["metrics"]["budgets"]
    # Build held-out positives from the reference mask using the original candidate order.
    y = np.asarray([bool(m & rare_mask) for m in masks])
    # Distinguish classification utility and coverage of distinct rare faults.
    counts = np.array([m.bit_count() for m in masks])
    # Compute AP for the exact fixed probabilities with no new fitting or calibration.
    ap = float(average_precision_score(y, frozen["scores"]["rare_logistic"])) if y.any() else None
    # Expose denominators so precision and recall can be interpreted on every circuit pool.
    out = {"positive_patterns": int(y.sum()) if rare_mask else None, "prevalence": float(y.mean()) if rare_mask else None,
           # Use true detection counts only for this retrospective diagnostic.
           "median_total": float(np.median(counts)), "low_positives": int((y & (counts <= np.median(counts))).sum()) if rare_mask else None,
           # Evaluate the frozen predictions on every declared rarity threshold.
           "classifier_ap": ap, "methods": {}}
    # Predefine all absolute and pool-relative total coverage targets.
    abs_targets = cfg["metrics"]["absolute_total_targets_percent"]
    # The pool ceiling supplies only a retrospective denominator.
    pool_targets = cfg["metrics"]["pool_achievable_targets_percent"]
    # Evaluate all five deployable orderings independently.
    for method, order in frozen["orders"].items():
        # Measure counts and prediction retrieval at all eight budgets.
        result, total, rare = profile(order, masks, rare_mask, unseen, universe, budgets)
        # Store timing once, at the primary rarity cutoff, because it is unchanged in sensitivity checks.
        if primary:
            # Keep three real timing curves rather than taking a median of individual increments.
            times = traces[method]
            # Attach actual median wall and CPU times to each matched fixed budget.
            for b in budgets:
                # Pair each prefix's costs to its own coverage and method.
                result["budgets"][str(b)]["seconds"] = np.median(times[:, b, :], axis=0).tolist()
            # Report first crossings on the complete modeled fault set.
            result["absolute_total"] = {p: crossing(total, p, universe, universe, times) for p in abs_targets}
            # Report pool-relative thresholds with their corresponding actual absolute coverage.
            result["achievable_total"] = {p: crossing(total, p, total[-1], universe, times) for p in pool_targets}
            # Include all measured first crossings on the complete reference rare set.
            result["absolute_rare"] = {p: crossing(rare, p, rare_mask.bit_count(), rare_mask.bit_count(), times) for p in (50, 90, 100)}
        # Store the unchanged frozen method's result under the current cutoff.
        out["methods"][method] = result
    # Summarize thirty different orders without assigning seed-zero timings to any other seed.
    profiles, crossings = [], {}
    # Use the frozen seed order so every per-seed result can be independently matched.
    for seed in cfg["permutation_seeds"]:
        # Recover this exact pre-label random permutation.
        order = frozen["random_orders"][str(seed)]
        # Compute the same measures used for all timed methods.
        result, total, rare = profile(order, masks, rare_mask, unseen, universe, budgets)
        # Save coverage curves compactly as areas and budget summaries.
        profiles.append(result)
        # Publish random crossing-count distributions only at the primary cutoff.
        if primary:
            # Keep unreachable cases as null entries rather than discarding seeds.
            definitions = [("absolute_total", total, universe, abs_targets), ("achievable_total", total, total[-1], pool_targets),
                           # The independent rare group supplies the complete rare denominator.
                           ("absolute_rare", rare, rare_mask.bit_count(), [50, 90, 100])]
            # Each threshold is evaluated separately on each of the thirty real permutations.
            for kind, curve, denom, levels in definitions:
                # Retain the position where each seed first crosses this threshold.
                for p in levels:
                    # Convert the shared crossing definition to counts without synthetic timings.
                    target = crossing(curve, p, denom, denom)
                    # Seed order is defined by the versioned permutation list.
                    crossings.setdefault(kind, {}).setdefault(p, []).append(target["patterns"] if target else None)
    # Report seed variation in each area's actual distribution and expose the original order.
    random = {k: distribution([r[k] for r in profiles]) for k in ("total_area", "rare_area")}
    # Keep per-budget means and ranges for counts and all classification-retrieval metrics.
    random["budgets"] = {str(b): {k: distribution([r["budgets"][str(b)][k] for r in profiles])
                                  # Read identical fields from the independently evaluated random profiles.
                                  for k in profiles[0]["budgets"][str(b)]} for b in budgets}
    # Capture dispersion at every defined first crossing for the 30 orders.
    if primary:
        # These counts have no assigned runtime outside seed zero.
        random["crossing_counts_by_seed"] = crossings
    # Keep the 30-order comparator distinct from the measured seed-zero method.
    out["random_30"] = random
    # Return paired outcomes for this pool and fixed evaluator definition.
    return out


# Evaluate the raw replay records on one pool and verify their pairing and rotation.
def pool_result(folder, seed, cfg, groups, unseen, universe):
    # Load the pre-label snapshot, evaluator labels and measured wall/CPU phases independently.
    frozen, labels, runs = [ranking.read_json(folder / file) for file in ("frozen.json", "labels.json", "timing.json")]
    # Match complete candidate IDs and bits, preserving leading zeros and row order.
    if labels["candidates"] != frozen["candidates"] or frozen["orders"]["random"] != frozen["random_orders"]["0"]:
        # A mismatch invalidates paired coverage or seed-zero timing.
        raise ValueError("Unmatched held-out labels or random seed zero")
    # Restore the complete arbitrary-width fault masks in candidate generation order.
    masks = [int(m, 16) for m in labels["masks"]]
    # Check every method and seed describes a true permutation of this candidate pool.
    identity = list(range(len(masks)))
    # Reject missing, repeated or out-of-range rows at the reporting boundary.
    if any(sorted(o) != identity for o in [*frozen["orders"].values(), *frozen["random_orders"].values()]):
        # Equality of full-pool ceilings alone would not detect every duplicated row.
        raise ValueError("Invalid final permutation")
    # Rebuild full prefix costs independently from actual phased wall/CPU durations.
    traces, components = {}, {}
    # Check all expected repetitions and all matched fixed/variable charges.
    for method in cfg["methods"]:
        # Reconstruct one unaveraged prefix curve per replay for both clocks.
        curves = [prefix_times(run[method]) for run in runs]
        # Reject missing simulations or repetitions before reporting a runtime.
        if np.shape(curves) != (cfg["timing"]["replays"], len(masks) + 1, 2):
            # Keep the 75 fully measured replays as the basis for every published median.
            raise ValueError("Incomplete runtime traces")
        # Retain all three curves until the target-specific medians are taken.
        traces[method] = np.asarray(curves)
        # Report startup and full-pool component costs separately, in wall/CPU order.
        parts = {k: np.median([r[method]["fixed"][k] for r in runs], axis=0).tolist() for k in runs[0][method]["fixed"]}
        # Include full-pool simulation and any prefix-dependent selection work.
        for key in ("simulation", "selection"):
            # Methods without an incremental selector have no such charge.
            if runs[0][method][key]:
                # Component medians explain costs; prefix totals use whole replay medians.
                parts[key] = np.median([np.sum(r[method][key], axis=0) for r in runs], axis=0).tolist()
        # Keep overhead accounting tied to the actual method and seed.
        components[method] = parts
    # Recover generalization diagnostics for both fraction regressors.
    y = np.array([m.bit_count() / universe for m in masks])
    # Use unrounded predictions for ranks and physically clipped values only for MAE.
    regression = {}
    # Compute error and association on exactly these unseen held-out candidates.
    for method in ("ridge", "tree"):
        # Use scores saved before any label audit.
        pred = np.asarray(frozen["scores"][method])
        # Retain undefined rank correlation for an all-tied predictor.
        correlation = float(spearmanr(y, pred).statistic) if np.ptp(y) and np.ptp(pred) else None
        # Expose score diversity to make ties or constant predictors visible.
        regression[method] = {"fraction_mae": float(np.mean(np.abs(y - np.clip(pred, 0, 1)))), "spearman": correlation,
                              # Count distinct raw scores before the seeded tie priority.
                              "distinct_scores": len(np.unique(pred))}
    # Separate total and rare universes, fixed and attainable targets, and offline acquisition costs.
    primary = str(cfg["reference"]["primary_observations"][1])
    # Evaluate each prespecified reference cutoff with exactly the same candidate ordering.
    levels = {k: evaluate_level(frozen, masks, r, unseen, universe, cfg, traces, k == primary) for k, r in groups.items()}
    # Report a paired area difference for each method versus both declared comparators.
    for level in levels.values():
        # Area differences are fractions of the complete relevant fault universe.
        for values in level["methods"].values():
            # Evaluate total- and rare-coverage effects separately.
            for field in ("total_area", "rare_area"):
                # Empty rare universes have no interpretable normalized effect size.
                if values[field] is not None:
                    # Subtract paired comparator areas on the same pool.
                    values[field + "_delta"] = {"vs_random_mean": values[field] - level["random_30"][field]["mean"],
                                                # Report the input-diversity delta independently of random variation.
                                                "vs_diversity": values[field] - level["methods"]["diversity"][field]}
    # Retain all pool-specific evidence for the separate five-pool aggregation.
    return {"seed": seed, "labels_sha256": ranking.digest(labels["masks"]), "matrix_audit_seconds": labels["seconds"],
            # Fixed per-pool timing components provide context for any observed runtime gains or losses.
            "runtime_components": components, "regression": regression, "thresholds": levels}


# Average paired pool results and apply the fixed engineering criterion to measured deployment time.
def aggregate(pools, cfg):
    # Weight the five independent candidate pools equally.
    primary = str(cfg["reference"]["primary_observations"][1])
    # Give each method its own summary including each absolute target's reachability.
    summary = {}
    # Use the timed seed-zero random permutation only for savings calculations.
    baselines = [v["thresholds"][primary]["methods"]["random"]["achievable_total"][95] for v in pools.values()]
    # Establish the five-pool baseline wall time and number of patterns at matched coverage.
    base_k, base_w = mean(t["patterns"] for t in baselines), mean(t["seconds"][0] for t in baselines)
    # Summarize all five methods under the same arithmetic and denominators.
    for m in cfg["methods"]:
        # Retrieve the matched per-pool method results without flattening candidate rows.
        rows = [p["thresholds"][primary]["methods"][m] for p in pools.values()]
        # Preserve means and ranges for both areas as well as fixed-budget coverage and runtime.
        result = {field: distribution([v[field] for v in rows]) for field in ("total_area", "rare_area")}
        # Average paired per-pool differences rather than aggregating unrelated timings or seeds.
        for field in ("total_area", "rare_area"):
            # Leave undefined endpoints visible rather than averaging a subset of pools.
            if result[field] is not None:
                # Publish mean and range of differences against both baselines.
                result[field + "_delta"] = {b: distribution([v[field + "_delta"][b] for v in rows])
                                            # Use the same two comparators across absolute and rare endpoints.
                                            for b in ("vs_random_mean", "vs_diversity")}
        # Use the actually simulated coverage crossing for this method's time and pattern counts.
        targets = [v["achievable_total"][95] for v in rows]
        # Compare the means as frozen, without averaging percentages across incompatible baselines.
        k, wall = mean(t["patterns"] for t in targets), mean(t["seconds"][0] for t in targets)
        # Record complete evidence for the prespecified ten-percent and positive-time criteria.
        result["engineering_95"] = {"mean_patterns": k, "mean_wall_seconds": wall, "mean_cpu_seconds": mean(t["seconds"][1] for t in targets),
                                    # Positive savings are required in addition to at least 10% fewer inputs.
                                    "pattern_reduction_fraction": 1 - k / base_k, "wall_seconds_saved": base_w - wall,
                                    # Use exact unrounded pattern totals for the 10% boundary.
                                    "passes": 10 * sum(t["patterns"] for t in targets) <= 9 * sum(t["patterns"] for t in baselines) and wall < base_w}
        # Aggregate the principal 50-pattern snapshot without attaching random mean timing to it.
        budget = [v["budgets"]["50"] for v in rows]
        # Preserve empirical spread for total and rare counts, and both measured clocks.
        result["at_50"] = {k: distribution([r[k] for r in budget]) for k in ("total", "rare", "unobserved")}
        # Wall and CPU use independent medians of three full, paired replay measurements.
        result["at_50"]["wall_seconds"] = distribution([r["seconds"][0] for r in budget])
        # CPU time describes host work and includes candidate-generation and selection phases.
        result["at_50"]["cpu_seconds"] = distribution([r["seconds"][1] for r in budget])
        # Keep the complete aggregate for this method even if it failed the engineering test.
        summary[m] = result
    # The thirty-shuffle mean has no measured runtime of its own.
    random = [p["thresholds"][primary]["random_30"] for p in pools.values()]
    # Describe variation in each pool's own random mean together with its five-pool mean.
    summary["random_30"] = {k: distribution([r[k]["mean"] if r[k] else None for r in random]) for k in ("total_area", "rare_area")}
    # Keep comparable absolute counts for the most frequently used fixed budget.
    summary["random_30"]["at_50"] = {k: distribution([r["budgets"]["50"][k]["mean"] for r in random]) for k in ("total", "rare", "unobserved")}
    # Return aggregate comparisons, treating the circuit as one held-out case study.
    return summary


# Verify and summarize one complete acquisition without refitting or resampling.
def summarize(folder):
    # The acquisition manifest exists only after all 75 measured replays pass.
    manifest = ranking.read_json(folder / "acquisition.json")
    # Check the source and netlist-validation binding before interpreting results.
    current = {"protocol": ranking.file_hash(study.ROOT / "configs/c1908_final_v1.json"), "manifest": ranking.file_hash(study.BUNDLE / "manifest.json"),
               # Tie the analysis to the actual validation artifact and collection implementation.
               "validation": ranking.file_hash(study.validation.REPORT), "collector": ranking.file_hash(Path(study.__file__))}
    # Refuse summaries that silently combine data and scientific code from different releases.
    if any(manifest["source"][k] != v for k, v in current.items()):
        # A changed protocol requires a different, explicitly exploratory analysis.
        raise ValueError("Final acquisition provenance mismatch")
    # Verify the stored byte digest of every raw file in the complete run.
    for path, expected in manifest["sha256"].items():
        # Timing-dependent files are checked against the actual run, never regenerated for comparison.
        if ranking.file_hash(folder / path) != expected:
            # Reject corrupted or accidentally cross-pool results.
            raise ValueError(f"Raw final evidence changed: {path}")
    # Use only the predeclared evaluation design.
    cfg = ranking.read_json(study.ROOT / "configs/c1908_final_v1.json")
    # Rebuild the independent reference distribution and all rarity definitions.
    raw = ranking.read_json(folder / "reference.json")
    # Derive memberships from the independent reference alone.
    groups, unseen, ref_report = reference_groups(raw, cfg["reference"])
    # Preserve the distinct number of faults in the full validated universe.
    universe = len(raw["ids"])
    # Check the exact dictionary against the external-circuit validator.
    if raw["ids"] != sorted(ranking.read_json(study.validation.REPORT)["fault_ids"]):
        # Out-of-order fault indices invalidate all mask interpretations.
        raise ValueError("Fault mask dictionary mismatch")
    # Evaluate each of the five pools separately.
    pools = {str(seed): pool_result(folder / str(seed), seed, cfg, groups, unseen, universe) for seed in cfg["candidate_generator"]["seeds"]}
    # Load actual offline training and tuning measurements from the pre-unsealing freeze.
    dev = ranking.read_json(study.BUNDLE / "development.json")
    # Report what was paid for training separately from deployment.
    fitted = ranking.read_json(study.BUNDLE / "manifest.json")
    # Keep offline dev costs as wall-seconds from that original machine run.
    offline = {"development_refit_wall": {m: e["refit_seconds"] for m, e in fitted["models"].items()},
               # Include the original grouping-based model search time.
               "development_final_tuning_wall": dev["final_tuning_seconds"],
               # Retain the measured cost of reconstructing the 8,000 development labels before the fit.
               "development_label_audit_wall": sum(v["label_replay_seconds"] for p in dev["preparation"].values() for v in p.values()),
               # Include the separate four-circuit reference acquisition used to define training rarity.
               "development_rarity_reference_wall": sum(v["reference_seconds"] for v in ranking.read_json(study.ROOT / "results/rare_reference_summary.json")["circuits"].values())}
    # Bind the newly written analysis code and frozen order receipt to the published evidence.
    return {"freeze_commit": "5e3dcf1b155db4c66583d4e275188a44e2620739", "acquisition": manifest,
            # Embed deterministic order fingerprints independently of timing-bearing hashes.
            "prelabel_freeze": ranking.read_json(folder / "freeze.json"), "analysis_sha256": ranking.file_hash(Path(__file__)),
            # Store offline and online measurements in their actual units with pool-level results.
            "fault_count": universe, "reference": ref_report, "offline": offline, "pools": pools, "aggregate": aggregate(pools, cfg)}


# Rebuild the report using verified raw artifacts from the original run or a fresh reproduction.
def main():
    # Keep analysis separable from the expensive real deployment replays.
    parser = argparse.ArgumentParser(description=__doc__)
    # Accept an explicitly supplied reproduction directory without changing the frozen design.
    parser.add_argument("--input", type=Path, default=study.BULK)
    # Support independent byte-for-byte reanalysis without replacing the published report.
    parser.add_argument("--output", type=Path, default=RESULT)
    # Resolve file locations only, with no model or metric overrides.
    args = parser.parse_args()
    # Save the complete checked report before printing any conclusions.
    ranking.save_json(args.output, summarize(args.input))
    # Name the resulting artifact for downstream independent checks.
    print(f"Verified and summarized all five c1908 pools in {args.output}", flush=True)


# Keep importing metric helpers independent of all final-circuit and model I/O.
if __name__ == "__main__":
    # Summarize one completed collection using its frozen evidence.
    main()
