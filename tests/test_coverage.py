"""Coverage accounting must use unions and keep every candidate."""

from dft_effectiveness.coverage import cumulative_coverage, greedy_order


# Check that coverage counts overlapping faults only once.
def test_coverage_counts_overlapping_faults_only_once():
    # Store detections for use in the following steps.
    detections = [{"a", "b"}, {"b", "c"}, set(), {"a", "b"}]
    # Require this result to match the stated expectation; otherwise fail the check.
    assert cumulative_coverage(detections, [0, 1, 2, 3]) == [0, 2, 3, 3, 3]


# Check that greedy prefers new coverage and preserves duplicate and empty candidates.
def test_greedy_prefers_new_coverage_and_preserves_duplicate_and_empty_candidates():
    # Store detections for use in the following steps.
    detections = [{"a", "b"}, {"a", "b"}, {"c"}, set()]
    # Require this result to match the stated expectation; otherwise fail the check.
    assert greedy_order(detections) == [0, 2, 1, 3]
    # Require this result to match the stated expectation; otherwise fail the check.
    assert cumulative_coverage(detections, greedy_order(detections)) == [0, 2, 3, 3, 3]


# Check that empty pool has zero coverage.
def test_empty_pool_has_zero_coverage():
    # Require this result to match the stated expectation; otherwise fail the check.
    assert greedy_order([]) == []
    # Require this result to match the stated expectation; otherwise fail the check.
    assert cumulative_coverage([], []) == [0]
