"""Independent examples for the final test's fixed denominators, cost pairing and seal."""

import importlib
from pathlib import Path

import numpy as np
import pytest

# All final-test entry points live in the same checkout as these small synthetic checks.
ROOT = Path(__file__).resolve().parents[1]


# Make sibling experiment scripts importable without starting any acquisition.
@pytest.fixture
# Restore the import path after each test to keep other tests independent.
def evaluation(monkeypatch):
    # Import the real implementation used for the published results.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    # Importing this module never opens the final netlist or generates labels.
    return importlib.import_module("summarize_c1908")


# Check both clocks and the exact prefix where each cost belongs.
def test_fixed_cost_once_and_incremental_selection(evaluation):
    # Fixed topology and generation are paid up front while selection is incremental.
    raw = {"fixed": {"generation": [2, 1], "topology": [1, 0.5]}, "simulation": [[3, 2], [4, 2]], "selection": [[1, 1], [2, 1]]}
    # Explicit sums catch charging diversity's second choice to the first selected pattern.
    np.testing.assert_allclose(evaluation.prefix_times(raw), [[0, 0], [7, 4.5], [13, 7.5]])
    # Nonincremental methods still pay their own startup and simulation costs.
    np.testing.assert_allclose(evaluation.prefix_times({**raw, "selection": []}), [[0, 0], [6, 3.5], [10, 5.5]])


# Match ceilings, overshoot, nulls and the median of matched per-replay costs.
def test_pool_relative_target_and_unreachable_absolute_target(evaluation):
    # This pool could cover only four of seven modeled faults.
    curve = [0, 1, 3, 4]
    # The same prefix has three distinct paired wall and CPU measurements.
    times = np.array([[[0, 0], [2, 1], [4, 3], [6, 4]], [[0, 0], [3, 2], [7, 3], [8, 5]], [[0, 0], [1, 1], [5, 2], [9, 7]]])
    # Fifty percent of the pool ceiling requires two faults; the second pattern overshoots to three.
    assert evaluation.crossing(curve, 50, 4, 7, times) == {"patterns": 2, "faults": 3, "absolute_fraction": 3 / 7, "seconds": [5, 3]}
    # Preserve unreached full-universe targets even when every ordering reaches the pool ceiling.
    assert evaluation.crossing(curve, 95, 7, 7, times) is None
    # An empty rare set has no defined threshold or time.
    assert evaluation.crossing([0, 0], 50, 0, 0) is None


# Repeated hits count once for rare faults and once per retrieved positive pattern.
def test_profile_counts_unseen_and_tied_lower_half(evaluation):
    # Bits zero and one represent rare faults, bit two is reference-unobserved.
    masks = [1, 1, 4, 2]
    # With all counts tied at the median, every positive is also in the modest-count stratum.
    p, total, rare = evaluation.profile([0, 1, 2, 3], masks, 3, 4, 5, [2, 3])
    # The duplicate rare detection changes classification retrieval without increasing distinct coverage.
    assert total == [0, 1, 1, 2, 3] and rare == [0, 1, 1, 1, 2]
    # The quarter includes prefix one and uses the entire rare universe.
    assert p["total_area"] == 0.2 and p["rare_area"] == 0.5
    # Verify the unobserved group is tracked outside the two rare faults.
    assert p["budgets"]["3"]["unobserved"] == 1 and p["budgets"]["3"]["rare"] == 1
    # A matched population denominator must recover both positives among the first two inputs.
    assert p["budgets"]["2"]["low_recall"] == 2 / 3 and p["budgets"]["2"]["precision"] == 1
    # Empty rarity definitions cannot generate a spurious normalized score.
    empty, _, _ = evaluation.profile([0, 1, 2, 3], masks, 0, 4, 5, [2])
    # Keep evaluable total coverage even when rare coverage is undefined.
    assert empty["rare_area"] is None and empty["total_area"] == 0.2 and empty["budgets"]["2"]["precision"] is None


# Verify the frozen duplicate rule catches both types of overlap without mutating its state.
def test_input_collisions_abort_without_resampling(evaluation):
    # Pre-reserve a single validation vector.
    occupied = {(0, 0)}
    # Successful reservations retain exact identities.
    evaluation.study.reserve(occupied, [(1, 0)])
    # Check an internal duplicate and an overlap with the tiny held-out sample.
    for candidates in ([(0, 1), (0, 1)], [(0, 1), (0, 0)]):
        # An invalid pool must never be silently filtered.
        with pytest.raises(ValueError, match="collision"):
            # Call the same guard used before acquiring the five final detection matrices.
            evaluation.study.reserve(occupied, candidates)
        # Neither rejected input pool can partially reserve bits.
        assert occupied == {(0, 0), (1, 0)}
