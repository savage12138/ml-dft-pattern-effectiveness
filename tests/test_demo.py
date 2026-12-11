"""Check the Gradio demo against the original held-out c1908 experiment."""

import pandas as pd
import pytest

from dft_effectiveness import demo
from dft_effectiveness.demo import rank_patterns, recorded_comparison, verify_patterns

# These pool-specific counts are published in the final c1908 experiment summary.
EXAMPLES = [("rare_logistic", 3182, 358), ("random", 2712, 70), ("diversity", 2994, 157), ("ridge", 2853, 115), ("tree", 2893, 200)]


# Compare the example pool with its published counts at a budget of 50 patterns.
def test_example_comparison_keeps_random_orders_and_times_paired():
    # Index the rows by method so changing their display order leaves this check valid.
    rows = recorded_comparison(19081001, 50).set_index("method")
    # Each individual order has its own total and rare counts in this particular pool.
    for method, total, rare in EXAMPLES:
        # Check the two cells in that method's row against the published counts.
        assert rows.loc[method, ["total", "rare"]].tolist() == [total, rare]
    # The average of 30 random orders can have fractional counts.
    assert rows.loc["random_30", ["total", "rare"]].tolist() == [2655.2, 69.6]
    # Only the designated seed-zero random order was timed in the original experiment.
    assert pd.isna(rows.loc["random_30", "wall_seconds"])
    # Pin the timing to the public record so a live or five-pool clock cannot replace it.
    assert rows.loc["random", "wall_seconds"] == pytest.approx(0.3273221221752465)


# Run a real prefix for each of the five methods available in the demo.
@pytest.mark.parametrize("method,total,rare", EXAMPLES)
# Check both distinct coverage totals and the per-pattern trace that produced them.
def test_verified_example_trace(method, total, rare):
    # Fetch the selected order independently of any observations made by the detector.
    ranked = rank_patterns(19081001, method, 50)
    # Simulate the same selected prefix using the demo's normal verification entry point.
    trace = verify_patterns(19081001, method, 50)
    # Verify that detection preserves all ordered identifiers, input bits and model scores.
    pd.testing.assert_frame_equal(trace[ranked.columns], ranked)
    # Each budget unit must represent a separate candidate in the trace.
    assert len(trace) == trace["pattern_id"].nunique() == 50
    # Each reported new total or rare hit adds exactly once to its distinct coverage.
    for gains, cumulative in [("new_total", "cumulative_total"), ("new_rare", "cumulative_rare")]:
        # Check each prefix so repeated detections cannot silently inflate intermediate counts.
        assert trace[gains].cumsum().tolist() == trace[cumulative].tolist()
    # Every newly discovered rare fault must also be a newly discovered modeled fault.
    assert trace["new_rare"].between(0, trace["new_total"]).all()
    # A pattern can hit already known faults, which add nothing to distinct coverage.
    assert trace["new_total"].between(0, trace["detected"]).all()
    # The last row must reproduce the independent published result for this pool and budget.
    assert trace[["cumulative_total", "cumulative_rare"]].iloc[-1].tolist() == [total, rare]


# Compare two interactive budgets with the classifier's original pre-label ranking.
def test_classifier_ranking_preserves_frozen_candidate_and_budget_prefix(monkeypatch):
    # Force a fresh model run so earlier cached scores cannot conceal access to labels.
    monkeypatch.setattr(demo, "_ranking", demo._ranking.__wrapped__)
    # Any request for detector output or saved observations would leak evaluation information.
    def forbid_labels(*args, **kwargs):
        # Stop the test immediately if the ranking path attempts to see these measurements.
        pytest.fail("Blind pattern ranking requested fault labels or reference observations.")
    # Disable both ways to acquire evaluation data, including the cached reference mask.
    for name in ["detect_faults", "recorded_summary", "_rare_faults"]:
        # Restore the normal evaluator automatically when this test ends.
        monkeypatch.setattr(demo, name, forbid_labels)
    # This first pattern and score were saved before the candidate labels were acquired.
    first = rank_patterns(19081001, "rare_logistic", 1)
    # Restrict the prediction view to rank, identity, bits, and the uncalibrated model score.
    assert list(first.columns) == ["rank", "pattern_id", "inputs", "score"]
    # Leading zeros in a 33-bit input matter to the simulator and to a downloaded trace.
    assert first.iloc[0]["inputs"] == "000000000010111000000110101001010"
    # Preserve the original identity and the display convention of a one-based rank.
    assert first.iloc[0][["pattern_id", "rank"]].tolist() == [859, 1]
    # Verify the model response independently of any simulated detection measurement.
    assert first.iloc[0]["score"] == pytest.approx(0.9999966487780617)
    # Increasing the budget expands the original selection without changing its first candidate.
    longer = rank_patterns(19081001, "rare_logistic", 10)
    # The same prefix must have the same ranks, pattern identities, input bits and scores.
    pd.testing.assert_frame_equal(first, longer.iloc[:1])
