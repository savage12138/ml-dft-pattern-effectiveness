"""Check that clicking a c1908 pattern displays the right signals and fault contributions."""

import re
from html import unescape
from pathlib import Path

import pytest

from dft_effectiveness.demo import rank_patterns, verify_patterns
from dft_effectiveness.inspector import render_inspector


# Compare visitor-visible text while allowing the layout to use spans, cards and line breaks.
def readable_text(markup):
    # Strip markup and normalize whitespace so visual styling does not affect the assertions.
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", markup)).split())


# Acquire the actual default simulation from the held-out benchmark once for these checks.
@pytest.fixture(scope="module")
# Keep the real input strings, including leading zeros, alongside their verified trace rows.
def verified_prefix():
    # Keep all 50 observations so the test uses the same session state as the opening demo.
    return verify_patterns(19081001, "rare_logistic", 50)


# Check a high-overlap second pattern as well as the first pattern with zero prior coverage.
def test_inspector_explains_two_real_patterns(verified_prefix):
    # These individually checked populations and fractions describe the healthy signal groups.
    expected = [
        # Rank one sets ten input pins, 516 gate outputs and twelve primary outputs high.
        (859, ("10 of 33", "516 of 880", "12 of 25"), ("30.3%", "58.6%", "48.0%")),
        # Rank two sets thirteen input pins, 528 gate outputs and six primary outputs high.
        (190, ("13 of 33", "528 of 880", "6 of 25"), ("39.4%", "60.0%", "24.0%")),
    # End the two reference examples.
    ]
    # Check the labels, counts and denominators against each specific selected row.
    for (_, row), (candidate_id, counts, percentages) in zip(verified_prefix.head(2).iterrows(), expected, strict=True):
        # The prediction-only view receives no verified contribution.
        markup = render_inspector(row["rank"], row["pattern_id"], row["inputs"])
        # Read each input tile in display order, including the zero-valued leading pins.
        bits = re.findall(r'aria-label="Input pin \d+, logic ([01])"', markup)
        # The bit strip must exactly match the candidate supplied to the simulator.
        assert "".join(bits) == row["inputs"]
        # Compare the text the visitor sees independently of markup around individual numbers.
        preview = readable_text(markup)
        # Keep the visible identity tied to the selected bits.
        assert f"Pattern {candidate_id}" in preview
        # The rank is relative to all 1,000 candidates even if the visitor chooses a smaller budget.
        assert f"Rank {row['rank']} of 1,000" in preview
        # Match the integer signal counts and the percentage of each corresponding population.
        for value in (*counts, *percentages):
            # Incorrect data from another clicked row should visibly change at least one metric.
            assert value in preview
        # A ranking click must never report measured detections before running the simulation.
        assert "Detected here" not in preview
        # Use the real trace measurements when checking what the same pattern reveals after simulation.
        measured = readable_text(render_inspector(row["rank"], candidate_id, row["inputs"], row))
        # Keep each trace measurement alongside the right user-facing metric.
        for label, column in [("Detected here", "detected"), ("New at this rank", "new_total"), ("New rare faults", "new_rare")]:
            # A detection set can include faults already found earlier in the selected order.
            assert f"{label} {row[column]:,} " in measured
        # Check the explanation of repeated detections with the independently verified overlap.
        assert f"already detected {row['detected'] - row['new_total']:,} of" in measured
        # The rare discoveries contribute to both reported cumulative totals.
        assert f"{row['cumulative_total']:,} distinct faults, including {row['cumulative_rare']:,} rare" in measured


# Import the optional UI in both the pytest console runner and Python module runner.
@pytest.fixture
# The simulator-only installation can still run the plain HTML rendering checks above.
def click_handler(monkeypatch):
    # Skip browser callback checks when the Gradio extra has not been installed.
    pytest.importorskip("gradio")
    # The Gradio entry point lives at the root of the repository.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from app import inspect_pattern

    # Return the handler that the ranking and verified trace tables actually call.
    return inspect_pattern


# Construct the same event metadata Gradio sends after a table cell is clicked.
def click_at_top_of_sorted_table(row):
    import gradio as gr

    # The displayed row ordering can differ from the experiment's original order.
    return gr.SelectData(None, {"index": [0, 1], "value": row["pattern_id"], "row_value": row.tolist()})


# Check Gradio's actual click handler with the second-ranked candidate sorted to row zero.
def test_sorted_click_uses_pattern_identity_before_and_after_simulation(verified_prefix, click_handler):
    # Define the experiment selected in the three browser controls.
    selection = (19081001, "rare_logistic", 50)
    # Choose a candidate with some previously found faults and some genuinely new discoveries.
    row = verified_prefix.iloc[1]
    # Report the second rank at the top of the sorted on-screen table.
    event = click_at_top_of_sorted_table(row)
    # Clicking before simulation must display only this candidate's healthy logic.
    blind, selected = click_handler(*selection, None, event)
    # Clicking after simulation includes only the current session's measured contribution.
    measured, measured_selection = click_handler(*selection, (selection, verified_prefix), event)
    # A sorted click selects the original rank and ID even though its screen row index is zero.
    assert selected == measured_selection == (selection, 2)
    # Both views represent candidate 190 and preserve the same ordered 33 bits.
    assert blind == render_inspector(2, 190, row["inputs"])
    # Check the second candidate's own trace row rather than the first visible row's result.
    assert measured == render_inspector(2, 190, row["inputs"], row)


# Change one control at a time so each dimension is required for a live trace match.
@pytest.mark.parametrize("selection", [(19081001, "rare_logistic", 10), (19081002, "rare_logistic", 50), (19081001, "ridge", 50)])
# Stale sessions must never reveal detections in a new experiment's inspector.
def test_control_change_hides_previous_trace(verified_prefix, click_handler, selection):
    # Rank the new prefix without evaluating any new fault results.
    row = rank_patterns(*selection).iloc[0]
    # The clicked row is valid for the current controls even while an older trace is available.
    event = click_at_top_of_sorted_table(row)
    # A change of seed, method or budget invalidates the published defaults' previous run.
    old_run = ((19081001, "rare_logistic", 50), verified_prefix)
    # Even the first-ranked pattern shared by two budgets must return to a blind inspection.
    preview, selected = click_handler(*selection, old_run, event)
    # Confirm both the new selection key and absence of the earlier simulation's measurements.
    assert selected == (selection, 1)
    # The full HTML must match the current candidate's prediction-only view.
    assert preview == render_inspector(1, row["pattern_id"], row["inputs"])


# A delayed click can arrive after the browser has switched experiments or shortened the prefix.
def test_old_row_click_cannot_override_new_controls(verified_prefix, click_handler):
    import gradio as gr

    # Use the previous selection's second row, which still has the same rank in the old table.
    event = click_at_top_of_sorted_table(verified_prefix.iloc[1])
    # Preserve the current inspector for either an out-of-budget rank or a different input pool.
    for seed, budget in [(19081001, 1), (19081002, 50)]:
        # A stale row carries its original ID and input bits even after another pool has been ranked.
        updates = click_handler(seed, "rare_logistic", budget, None, event)
        # Leave both the visible inspector and selected row unchanged.
        assert updates == (gr.skip(), gr.skip())
