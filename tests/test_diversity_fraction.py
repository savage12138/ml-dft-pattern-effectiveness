"""Regression checks for Hamming selection, normalized targets, grouped fitting and timing."""

import importlib
from pathlib import Path

import numpy as np
import pytest

# Resolve sibling scientific scripts relative to the test file.
ROOT = Path(__file__).resolve().parents[1]


# Import the real command-line entry point without running the experiment.
@pytest.fixture
# Use pytest's temporary search path so other tests retain their own environment.
def driver(monkeypatch):
    # Make the experiment's sibling imports available.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    # Return the module containing the tested production functions.
    return importlib.import_module("run_diversity_fraction")


# Check every greedy decision independently, including ties, duplicates and byte padding.
def test_diversity_is_exact_farthest_first(driver):
    # Compare a wide input representation with independent coordinate-by-coordinate distances.
    rng = np.random.default_rng(730)
    # Use a width that crosses several byte boundaries and a machine word.
    patterns = rng.integers(0, 2, size=(24, 69)).tolist()
    # Include two additional copies of one candidate to exercise zero-distance ties.
    patterns.extend([patterns[0], patterns[0]])
    # Use the declared tie order as the initial choice and deterministic secondary key.
    priority = driver.ranking.random_order(len(patterns), 7)
    # Build an independent slow reference that recomputes distances to all selected vectors.
    selected = [priority[0]]
    # Re-evaluate the full remaining set at every prefix.
    while len(selected) < len(patterns):
        # Retain the seeded tie ordering by scanning unselected indices in priority order.
        remaining = [i for i in priority if i not in selected]
        # Calculate true normalized Hamming distances directly from differing input bits.
        minimum = {}
        # Score each candidate by its closest previously selected neighbor.
        for i in remaining:
            # Recompute all pairwise distances without using the production nearest-distance cache.
            minimum[i] = min(np.mean(np.not_equal(patterns[i], patterns[j])) for j in selected)
        # The first maximum in priority order wins every tie.
        selected.append(max(remaining, key=minimum.__getitem__))
    # Check all prefixes, including the final retained duplicates.
    assert list(driver.diverse_indices(patterns, 7)) == selected


# Check the real fitted objects against a hand-calculated pooled fraction.
@pytest.mark.parametrize("method,setting", [("ridge", {"alpha": 1}), ("tree", {"max_depth": 2, "min_samples_leaf": 1})])
# Expose an error that would arise from a shared denominator or unnormalized pooled counts.
def test_fraction_target_uses_each_circuits_universe(driver, method, setting):
    # Repeat the same varying features in both circuits so differences in targets must average out.
    x = np.array([[0], [1], [2], [3]])
    # The small circuit detects half its faults on every input.
    small = driver.cross.TrainingPool(x, np.full(4, 5), [], 10)
    # The larger circuit detects one tenth of its faults on every input.
    large = driver.cross.TrainingPool(x, np.full(4, 10), [], 100)
    # Fit the full pipeline including training-only column selection.
    model = driver.fit_model(method, setting, {"small": small, "large": large}, 17)
    # The expected average at each feature value is (0.5 + 0.1) / 2.
    np.testing.assert_allclose(model.predict(x), np.full(4, 0.3))


# Check that inner validation never splits the c499/c1355 family or uses the outer holdout.
def test_fraction_inner_group_boundaries(driver, monkeypatch):
    # Use the two families eligible when c432 is held out.
    families = [["c880"], ["c499", "c1355"]]
    # Give each circuit a different denominator and a constant truth of one half.
    pools = {}
    # Construct recognizable matrices so prediction calls also reveal their exact validation circuit.
    for i, name in enumerate(("c880", "c499", "c1355"), start=1):
        # Two rows provide a nonempty coverage budget without a real simulation.
        pools[name] = driver.cross.TrainingPool(np.full((2, 1), i), np.full(2, i), [list(range(i))] * 2, 2 * i)
    # Record every inner fit for both models.
    seen = []

    # Return exact fractional predictions and verify the fitting boundary on every prediction.
    def spy(method, setting, eligible, seed):
        # Capture whole eligible circuits prior to any held-circuit prediction.
        seen.append((method, tuple(eligible)))

        # Provide only a prediction interface, like the fitted numerical estimator.
        class Model:
            # Inspect which held circuit supplied the validation matrix.
            def predict(self, x):
                # Training on the singleton must validate on either member of the pair.
                if list(eligible) == ["c880"]:
                    # Both paired circuits must come from outside the fitting data.
                    assert x[0, 0] in (2, 3)
                # Training on the pair must exclude the singleton.
                else:
                    # Check actual membership and the validation row fingerprint.
                    assert list(eligible) == ["c499", "c1355"] and x[0, 0] == 1
                # Exact fractional predictions give zero error for all three denominators.
                return np.full(len(x), 0.5)

        # Use the spy instead of fitting a numerical model for this isolation test.
        return Model()

    # Observe split handling while retaining the production aggregate and tie-breaking rules.
    monkeypatch.setattr(driver, "fit_model", spy)
    # Use two tied ridge settings to check declared-order tie breaking.
    rules = {"ridge_alphas": [1, 10], "tree_depths": [2], "tree_min_samples_leaf": 10}
    # Leave the single validation budget and both seeds explicit.
    config = {"model_seed": 1, "validation_tie_seed": 2, "validation_budgets": [1]}
    # Run selection on exactly the two supplied training families.
    chosen, trials = driver.tune(pools, families, config, rules)
    # Every trial must have scored the fraction over that specific circuit's universe.
    assert all(t["rmse"] == 0 for values in trials.values() for t in values)
    # Check all three reported inner validation identities.
    assert set(trials["tree"][0]["per_circuit"]) == {"c499", "c1355", "c880"}
    # Each of the three grid settings must fit on each of the two inner groups.
    assert len(seen) == 6 and chosen["ridge"] == {"alpha": 1}


# Verify that a small diversity prefix is billed for exactly that many selector decisions.
def test_diversity_incremental_clock(driver, monkeypatch):
    # Give each successive timing boundary a deterministic integer timestamp.
    ticks = iter(range(100))
    # Replace only the selection timer, retaining real bit packing and order construction.
    monkeypatch.setattr(driver, "perf_counter", lambda: next(ticks))
    # Four asymmetric bit patterns are sufficient to produce an entire selection trace.
    patterns = [(0, 0), (1, 1), (0, 1), (1, 0)]
    # Time the actual four-step input-only method.
    order, costs, increments, _ = driver.make_order("diversity", None, patterns, {}, 1)
    # Model preparation is absent and the four steps each consume exactly one timer interval.
    assert costs == {} and increments == [1, 1, 1, 1]

    # Supply only known simulator times while retaining the driver's real cost combination.
    def simulation(circuit, rows, labels, permutation, fixed):
        # Require the paired permutation frozen by the method just above.
        assert permutation == order and fixed == {}
        # Distinct synthetic detector costs let us detect charging all four steps at prefix one.
        return {"online_seconds": [0, 2, 4, 6, 8]}

    # Intercept detector calls rather than measuring real wall-clock time.
    monkeypatch.setattr(driver.ranking, "time_order", simulation)
    # Supply the single frozen method and one replay for the unit test.
    frozen = {"orders": {"diversity": order}}
    # Use the same seed for recomputing the permutation.
    runs = driver.replay(None, patterns, {}, frozen, [], {"timing_repetitions": 1, "test_tie_seed": 1})
    # Each prefix pays one unit per selection plus two units per detector call.
    assert runs[0]["diversity"]["online_seconds"] == [0, 3, 6, 9, 12]
