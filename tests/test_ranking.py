"""Behavioral checks for the c432 ranking, selection, provenance, and timing rules."""

import importlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from dft_effectiveness import fault_universe, ranking, read_bench
from dft_effectiveness.coverage import cumulative_coverage

# Locate the tracked evidence without depending on pytest's working directory.
ROOT = Path(__file__).resolve().parents[1]


# Expose the script using the same sibling-module imports as its CLI.
@pytest.fixture
# Let pytest restore the import path automatically after each requesting test.
def driver(monkeypatch):
    # Make validate_faults and its independent reference helper importable.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    # Importing the driver must not run or retune the experiment.
    return importlib.import_module("run_ranking_experiment")


# Duplicate vectors must stay on one side of the split without discarding any candidate.
def test_group_split_and_overlap():
    # Include repeats at nonadjacent IDs to catch position-based splitting.
    patterns = [(0, 0), (0, 1), (1, 0), (0, 0), (1, 1), (0, 1)]
    # Split complete input-vector groups into equal-size group partitions.
    train, valid = ranking.split_development(patterns, 0.5, 9)
    # Ensure each original row appears exactly once across the two partitions.
    assert sorted([*train, *valid]) == list(range(len(patterns)))
    # Duplicate groups must have no shared bits across the boundary.
    ranking.require_disjoint([patterns[i] for i in train], [patterns[i] for i in valid])
    # A repeated pattern within the final pool is allowed.
    ranking.require_disjoint(patterns[:1], [patterns[1], patterns[1]])
    # Even one cross-pool overlap must abort evaluation.
    with pytest.raises(ValueError, match="overlap"):
        # Include a development vector at the end to catch first-row-only checks.
        ranking.require_disjoint(patterns[:1], [patterns[1], patterns[0]])


# Check the fitted mask, scaling, PCA subspace, and reuse of training statistics.
def test_training_only_transforms():
    # The first two columns vary together while the third is constant during training.
    train = np.array([[-1, -2, 8], [0, 0, 8], [1, 2, 8]], dtype=float)
    # Fit one ridge pipeline on the training data only.
    model = ranking.make_model("pca_ridge", {"alpha": 1, "variance": 0.95}, 3)
    # Pass counts to ridge without letting the transformer see any validation rows.
    model.fit(train, [1, 2, 3])
    # Introduce a held-out value that would activate the constant column if included in fitting.
    predictions = model.predict([[100, -200, 9999], [100, -200, 8]])
    # Both predictions must match because the training-only mask drops column three.
    np.testing.assert_allclose(predictions[0], predictions[1])
    # Confirm held-out extremes did not change the scaler's means or scales.
    np.testing.assert_allclose(model["scale"].mean_, [0, 0])
    # The training population variance is two thirds for the first column.
    np.testing.assert_allclose(model["scale"].scale_, np.sqrt(2 / 3) * np.array([1, 2]))
    # The standardized line has just one component with equal weights up to sign.
    np.testing.assert_allclose(abs(model["pca"].components_), [[2**-0.5, 2**-0.5]])
    # Check the forest performs constant removal but retains its original axes.
    forest = ranking.make_model("random_forest", {"n_estimators": 2, "max_depth": 2}, 3)
    # Trees must not receive PCA coordinates or scaled values.
    assert list(forest.named_steps) == ["constant", "model"]


# Verify novelty with a reference line and an exactly orthogonal point.
def test_spe_reconstruction():
    # Each training coordinate has mean zero and standard deviation one.
    model = ranking.SPEModel(0.95).fit([[-1, -1], [1, 1]])
    # A point along the line reconstructs exactly; (1,-1) projects to the origin.
    np.testing.assert_allclose(model.score_samples([[2, 2], [1, -1]]), [0, 2], atol=1e-12)


# A stable descending sort must preserve the same random priority for all exact ties.
def test_ties_and_permutation():
    # Mix equal and unequal scores so both sorting rules matter.
    scores = [1, 2, 1, 2, 0, 1]
    # Independently generate the expected common tie priority.
    priority = list(range(len(scores)))
    # Shuffle just once before separating the score groups.
    random.Random(54).shuffle(priority)
    # Gather all members of each score group in their preshuffled order.
    expected = [i for value in (2, 1, 0) for i in priority if scores[i] == value]
    # Verify every candidate survives with the exact promised order.
    assert ranking.ranked_order(scores, 54) == expected
    # Verify an all-equal score vector reduces exactly to the common priority.
    assert ranking.ranked_order([0] * len(scores), 54) == priority


# A repeated fault contributes only once and the unobserved fourth fault stays in the denominator.
def test_distinct_coverage_and_invalid_rankings():
    # Include overlap, a repeated detection set, and a candidate with no detections.
    sets = [{"a", "b"}, {"b", "c"}, {"a", "b"}, set()]
    # Exercise repeated and empty sets before the last new fault.
    order = [2, 3, 0, 1]
    # Work out every prefix independently by taking distinct unions.
    assert cumulative_coverage(sets, order) == [0, 2, 2, 2, 3]
    # Average two full-universe fractions equally.
    assert ranking.coverage_objective(sets, order, [1, 4], 4) == (2 / 4 + 3 / 4) / 2
    # Exercise missing indices, duplicates, and invalid positions separately.
    for invalid in ([0, 1, 2], [0, 0, 2, 3], [0, 1, 2, 4]):
        # Partial or corrupt permutations must be rejected before evaluation.
        with pytest.raises(ValueError, match="exactly once"):
            # Pass the invalid ranking through the real objective.
            ranking.coverage_objective(sets, invalid, [1], 4)
    # Out-of-range budgets and invalid score arrays must also fail explicitly.
    with pytest.raises(ValueError, match="budgets"):
        # A complete ordering of four patterns has no fifth prefix.
        ranking.coverage_objective(sets, order, [5], 4)
    # Neither missing predictions nor a two-dimensional matrix defines a valid ordering.
    for invalid in ([1, float("nan")], [[1], [2]]):
        # Check that numerical validation precedes sorting.
        with pytest.raises(ValueError, match="one-dimensional"):
            # Exercise the same entry point used by every model.
            ranking.ranked_order(invalid, 0)


# Inspect the actual train/validation arguments for all three grids and the fresh final fits.
def test_selection_uses_only_development_partitions(driver, monkeypatch):
    # Use a tiny reproducible population with a unique numeric fingerprint in each row.
    patterns = ranking.generate_patterns(10, 20, 123)
    # Give each synthetic candidate two varying values and one unique first-column ID.
    matrix = np.array([[i, i % 3] for i in range(len(patterns))], dtype=float)
    # Encode a distinct label count on each row so swapped labels are detectable.
    labels = [{"detection_count": i, "detected_faults": list(range(i))} for i in range(len(patterns))]
    # Reduce each grid to one trial for this orchestration test.
    config = json.loads((ROOT / "configs/c432_ranking_v1.json").read_text())
    # Retain each method's declared parameter types.
    config["models"] = {k: [grid[0]] for k, grid in config["models"].items()}
    # Use valid prefix lengths for this much smaller validation partition.
    config["validation_budgets"] = [1, 2]
    # Calculate the expected group split without using any labels.
    train, valid = ranking.split_development(patterns, config["validation_fraction"], config["split_seed"])
    # Record which methods actually reach selection.
    calls = []

    # Inspect the data passed by the driver before executing its real scoring logic.
    def observe(name, grid, train_x, train_y, valid_x, valid_sets, *args):
        # Compare full rows in training order to catch leakage and row misalignment.
        np.testing.assert_array_equal(train_x, matrix[train])
        # Unique count labels must correspond to the same training indices.
        np.testing.assert_array_equal(train_y, train)
        # Held-out development rows are supplied only in the validation argument.
        np.testing.assert_array_equal(valid_x, matrix[valid])
        # Verify the full validation labels too.
        assert valid_sets == [labels[i]["detected_faults"] for i in valid]
        # Mark this specific method as inspected.
        calls.append(name)
        # Still exercise the real training and selection pipeline.
        return ranking.select_parameters(name, grid, train_x, train_y, valid_x, valid_sets, *args)

    # Intercept the driver's selection interface while leaving numerical fitting intact.
    monkeypatch.setattr(driver, "select_parameters", observe)
    # Final fitting can happen only after all supervised trial calls are complete.
    models, split, _ = driver.fit_development(config, patterns, matrix, labels, 20)
    # Require all three grids and the original development split.
    assert calls == list(config["models"]) and split["training"] == train.tolist()
    # Final ridge and PCA transforms must now have seen the entire development pool.
    assert models["ridge"]["scale"].n_samples_seen_ == len(patterns)
    # Confirm the final unsupervised subspace also uses every development row.
    assert models["spe"].pca_.n_samples_ == len(patterns)


# Stale source bytes, changed benchmark bytes, or reference mismatches invalidate labeling.
def test_provenance_and_join(driver):
    # Read the actual validated fault universe and exercise all three independent checks.
    circuit = read_bench(ROOT / "data/raw/c432.bench")
    # Ask the driver to verify the same reports used by the production run.
    pilot, features = driver.verify_sources(ROOT, {fault.id for fault in fault_universe(circuit)})
    # Require the prior labeling and extraction milestones to refer to identical bytes.
    assert pilot["netlist_sha256"] == features["netlist_sha256"]
    # Start with an authentic independently saved comparison.
    report = driver.read_json(ROOT / "results/c432_fault_validation.json")
    # Corrupt each independent guard in isolation.
    for change in ({"source_sha256": {}}, {"netlist_sha256": "stale"}, {"deductive_mismatch_count": 1}):
        # Check tampering against the original expected digests.
        with pytest.raises(ValueError):
            # Dictionary merging changes only the selected evidence field.
            driver.check_report(report | change, report["netlist_sha256"], report["source_sha256"])
    # Equal counts and leading zeros must never conceal a wrong row join.
    for wrong in ({"pattern_id": 1, "inputs": "01"}, {"pattern_id": 0, "inputs": "10"}):
        # Require an explicit mismatch on either field.
        with pytest.raises(ValueError, match="IDs or input bits"):
            # Simulate joining a feature row with an incorrect label row.
            driver.check_alignment([{"pattern_id": 0, "inputs": "01"}], [wrong])


# Cost-to-target must use the first attainable whole-fault prefix and its own timing curve.
def test_target_cost(driver):
    # Supply three deliberately different prefix timings.
    runs = [{"random": {"online_seconds": [0, 1, v, 20]}} for v in (8, 6, 7)]
    # Four of five faults first appear at prefix two.
    result = driver.target_cost([0, 3, 4, 4], runs, "random", 5, 75)
    # Preserve raw repeats in run order and reduce only for the median.
    assert result == {"patterns": 2, "detected": 4, "seconds": [8, 6, 7], "median_seconds": 7}
    # Five of five faults are required for 98 percent, which this pool never reaches.
    assert driver.target_cost([0, 3, 4, 4], runs, "random", 5, 98) is None


# Verify the driver creates the independent pool only after refitting and freezes it before labeling.
def test_holdout_barrier(driver, monkeypatch, tmp_path):
    # Use the real fixed protocol and source evidence with private temporary bulk outputs.
    for folder in ("configs", "scripts", "src", "tests"):
        # Share the read-only code and protocol used for provenance checks.
        (tmp_path / folder).symlink_to(ROOT / folder, target_is_directory=True)
    # Keep generated figures and summaries isolated even if a future driver changes write order.
    (tmp_path / "results").mkdir()
    # Copy the original reports so the driver can check evidence in its normal location.
    for report in (ROOT / "results").glob("*.json"):
        # Only the original evidence files are needed for this pre-label test.
        if "ranking" not in report.name:
            # A temporary copy keeps tracked results outside the test's write paths.
            shutil.copyfile(report, tmp_path / "results" / report.name)
    # Keep raw evidence read-only from this test's perspective.
    (tmp_path / "data").mkdir()
    # Make original netlists available while separating all generated data.
    (tmp_path / "data/raw").symlink_to(ROOT / "data/raw", target_is_directory=True)
    # Route the production driver through the temporary artifact directory.
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    # Keep references to the real calls so development executes normally.
    generate, fit, label = driver.generate_patterns, driver.fit_development, driver.label_pool
    # Track the completed fits independently of the production driver's summary.
    fitted = []

    # Mark the fit boundary only after the production routine returns its fresh models.
    def observe_fit(*args):
        # Exercise actual validation selection and full-development refitting.
        result = fit(*args)
        # Record all returned models so early test generation cannot pass.
        fitted.extend(result[0])
        # Give the caller the unmodified estimators and split.
        return result

    # Reject drawing test candidates before the four final estimators exist.
    def observe_generation(width, count, seed):
        # Distinguish final-pool generation using the fixed independent seed.
        if seed == 20261124:
            # Check all supervised and unsupervised refits have returned.
            assert set(fitted) == {"ridge", "random_forest", "pca_ridge", "spe"}
        # Use the original reproducible generator for both pools.
        return generate(width, count, seed)

    # Stop at the first request for test labels after inspecting the on-disk freeze.
    def observe_labels(circuit, patterns, universe):
        # Identify the development inputs by their canonical ordered identity hash.
        identities = driver.identities(patterns)
        # Compare against the earlier milestone independently of the current driver's state.
        expected = driver.read_json(ROOT / "results/c432_feature_summary.json")
        # Development labels may be computed before the frozen artifact exists.
        if driver.digest(identities) == expected["candidates_sha256"]:
            # Run the real detector and original pilot fingerprint check.
            return label(circuit, patterns, universe)
        # A missing artifact here means the driver has accessed holdout labels too early.
        frozen = driver.read_json(tmp_path / "data/processed/c432_ranking_v1/frozen.json")
        # Candidate identity and order must already match the requested labels.
        assert frozen["candidates"] == identities
        # Validate each pre-label ranking directly against its frozen score vector.
        for name, scores in frozen["scores"].items():
            # The protocol defines one common test tie seed.
            assert frozen["orders"][name] == ranking.ranked_order(scores, 2026112401)
        # Verify all 30 label-free random permutations also exist before labeling.
        for seed in range(30):
            # Recreate each shuffle from scratch to detect reused or missing permutations.
            assert frozen["random_orders"][str(seed)] == driver.random_order(len(patterns), seed)
        # End this boundary test before expensive evaluation-only replays and publication.
        raise StopIteration("verified pre-label freeze")

    # Observe each boundary without replacing its scientific calculations.
    monkeypatch.setattr(driver, "fit_development", observe_fit)
    # Check final pool generation on entry, before returning any bits.
    monkeypatch.setattr(driver, "generate_patterns", observe_generation)
    # Intercept the first call capable of supplying test ground truth.
    monkeypatch.setattr(driver, "label_pool", observe_labels)
    # Require the driver to reach the inspection point and pass every guard.
    with pytest.raises(StopIteration, match="verified pre-label freeze"):
        # Exercise the actual command-line orchestration.
        driver.main()
