"""Check the rare-fault definition, family support and coverage denominators."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest


# Resolve script imports from the same checkout as this suite.
@pytest.fixture
# Expose the command-line helpers without starting reference acquisition or fitting.
def driver(monkeypatch):
    # Import sibling experiment modules using pytest's reversible search-path change.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    # Load the same implementation used to generate the published summary.
    return importlib.import_module("run_rare_faults")


# Include observations at the threshold and exclude unobserved faults at every level.
def test_rarity_boundaries_and_intervals(driver):
    # Name each synthetic fault after its independent detection count.
    counts = {str(k): k for k in (0, 1, 10, 11, 20, 21, 40, 41, 4096)}
    # At a quarter percent the integer upper bound is ten observations.
    assert driver.reference.rare_set(counts, 4096, 0.25) == {"1", "10"}
    # At half a percent faults observed twenty-one times become too frequent.
    assert driver.reference.rare_set(counts, 4096, 0.5) == {"1", "10", "11", "20"}
    # The sensitivity cutoff admits forty observations and still excludes zero.
    assert driver.reference.rare_set(counts, 4096, 1) == {"1", "10", "11", "20", "21", "40"}
    # Check the confidence limits at zero, the primary cutoff, and saturation.
    for k in (0, 1, 20, 4096):
        # Use a separately implemented binomial score interval for these cases.
        interval = binomtest(k, 4096).proportion_ci(method="wilson")
        # Both finite-sample endpoints must match this independent calculation.
        np.testing.assert_allclose(driver.reference.wilson(k, 4096), interval, atol=1e-14)


# Separate positive pattern retrieval, rare coverage, and reference-unobserved discoveries.
def test_coverage_with_duplicate_hits_and_unreachable_rare_fault(driver):
    # Three patterns hit rare faults, but the first two ranked hits detect the same one.
    detections = [{"r1", "common"}, {"r1"}, {"unseen"}, {"r2", "common"}]
    # Include an empirical rare fault that this candidate population never detects.
    rare = {"r1", "r2", "missed"}
    # Compute statistics for the full five-fault universe on the specified permutation.
    result, curve = driver.profile([1, 0, 2, 3], detections, rare, {"unseen"}, 5, [1, 2, 3, 4])
    # Count each rare fault once and keep the initial zero prefix.
    assert curve == [0, 1, 1, 1, 2]
    # This four-row pool has exactly one prefix in its first-quarter average.
    assert result["rare_area"] == pytest.approx(1 / 3) and result["total_area"] == 0.2
    # Only the one-hit positive row is in the lower half of all detection counts.
    second = result["budgets"]["2"]
    # Both prefix candidates are positive and together they cover only one rare fault.
    assert (second["positive"], second["precision"], second["recall"]) == (2, 1, 2 / 3)
    # Retrieval under the low-total stratum uses its own positive denominator.
    assert (second["low_positive"], second["low_recall"]) == (1, 1)
    # Reference-unobserved discoveries are outside the rare universe but inside total coverage.
    assert result["budgets"]["3"]["unobserved"] == 1 and result["budgets"]["3"]["total"] == 3
    # An empty empirical rare set has undefined fractions while total coverage stays measurable.
    empty, _ = driver.profile([1, 0, 2, 3], detections, set(), {"unseen"}, 5, [4])
    # A missing denominator must never look like a valid coverage or retrieval estimate.
    assert empty["rare_area"] is None and empty["budgets"]["4"]["precision"] is None
    # A nonempty rare universe with no successful candidates has zero coverage and undefined recall.
    missed, _ = driver.profile([1, 0, 2, 3], detections, {"missed"}, set(), 5, [4])
    # Distinguish zero precision on known targets from undefined recall with no positives.
    assert (missed["rare_area"], missed["budgets"]["4"]["precision"], missed["budgets"]["4"]["recall"]) == (0, 0, None)


# Check the actual training-only scaling, probability column and minimum class support.
def test_family_fit_and_estimability(driver):
    # Use a shared two-circuit family and an unrelated singleton for the fitting side.
    families = [["c880"], ["c499", "c1355"]]
    # A constant column exercises variance filtering and a shifted feature reveals training means.
    features = np.column_stack((np.arange(20), np.ones(20)))
    # Use a perfectly ordered two-class pattern for the singleton and one member of the pair.
    target = np.repeat([0, 1], 10)
    # An undefined member of an otherwise estimable family contributes no fitting rows.
    eligible = {"c880": (features, target), "c499": (features + 100, None), "c1355": (features, target)}
    # The class threshold is fixed independently of anything on the held-out side.
    rules = {"min_training_per_class": 10, "classifier": {"C": 1, "class_weight": "balanced"}}
    # Fit using precisely the two eligible families.
    scorer, support = driver.fit_fold(eligible, families, rules)
    # The empty-map member supplies neither features nor synthetic negative labels.
    assert support["c499"] is None and support["c1355"] == {"positive": 10, "negative": 10}
    # The held-out and undefined rows cannot influence either the constant mask or scaling mean.
    np.testing.assert_allclose(scorer.model.named_steps["standardscaler"].mean_, [9.5])
    # Verify the true positive-class probability is used for descending ranking.
    np.testing.assert_allclose(scorer.predict(features), scorer.model.predict_proba(features)[:, 1])
    # The positive-class examples should receive higher scores in this simple ordered example.
    assert scorer.predict(features)[-1] > scorer.predict(features)[0]
    # Reject any extra held-family circuit accidentally handed to the training API.
    with pytest.raises(ValueError, match="eligible families"):
        # Adding c432 would violate this fold even with legitimate feature rows.
        driver.fit_fold({**eligible, "c432": (features, target)}, families, rules)
    # Enforce per-family support even if pooled examples include both classes.
    assert driver.fit_fold({**eligible, "c880": (features, target * 0)}, families, rules)[0] is None
    # Disallow estimation below the pooled minimum despite both families supporting both classes.
    assert driver.fit_fold(eligible, families, {**rules, "min_training_per_class": 21})[0] is None
