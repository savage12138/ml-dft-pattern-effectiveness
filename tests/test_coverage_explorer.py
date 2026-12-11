"""Exercise chart-to-inspector selection and pairwise coverage with real c1908 vectors."""

import json
import re
from html import unescape
from pathlib import Path

import pytest

from dft_effectiveness.coverage_chart import render_coverage_chart
from dft_effectiveness.demo import verify_patterns
from dft_effectiveness.inspector import render_inspector
from dft_effectiveness.pattern_pair import render_pattern_pair

# Use the same default experiment as the local Gradio demo.
SELECTION = (19081001, "rare_logistic", 50)


# Reuse a real run with fifty distinct candidates across these interactive checks.
@pytest.fixture(scope="module")
# Keep original candidate IDs, ordered inputs and the verified measurements together.
def trace():
    # Use the same public simulator entry point as a visitor's verification request.
    return verify_patterns(*SELECTION)


# Read visitor-facing text without depending on the particular arrangement of cards or spans.
def visible_text(markup):
    # Fold whitespace and preserve punctuation, percentages and thousands separators.
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", markup)).split())


# Decode a data attribute the chart supplies to its browser interaction code.
def chart_values(markup, attribute):
    # Unescape quoted JSON so the test sees the same sequence the browser receives.
    return json.loads(unescape(re.search(rf'data-{attribute}="([^"]+)"', markup)[1]))


# Check that the browser renders real points and only the published random checkpoints.
def test_chart_data_identifies_every_verified_candidate(trace):
    # Start with the second candidate highlighted as if a table row had just been selected.
    markup = render_coverage_chart(SELECTION, trace, 2)
    # These columns define the actual point identity and the readouts for both coverage modes.
    columns = ["pattern_id", "new_total", "new_rare", "cumulative_total", "cumulative_rare"]
    # Keep every rank, including later candidates that add zero faults.
    assert chart_values(markup, "points") == trace[columns].values.tolist()
    # The published baseline has independent observations at four of these fifty budgets.
    assert chart_values(markup, "checkpoints") == [[1, 753, 1], [10, 2348, 31], [25, 2666, 61], [50, 2712, 70]]
    # The declared selected rank and run identity must accompany the chart's click data.
    assert chart_values(markup, "selected") == 2
    # The random ordering already displays its own live coverage, including at a single rank.
    random_selection = (19081001, "random", 1)
    # Simulate the one-point case to avoid inventing a second point for the baseline.
    single = render_coverage_chart(random_selection, verify_patterns(*random_selection), 1)
    # The sole measured point still carries its correct cumulative counts.
    assert len(chart_values(single, "points")) == 1 and chart_values(single, "points")[0][-2:] == [753, 1]
    # Repeating the same series as a separate baseline would double-label the live point.
    assert chart_values(single, "checkpoints") == []


# Import the optional Gradio app only for tests that exercise real event objects.
@pytest.fixture
# Use the same import convention as the existing table-click tests.
def chart_handler(monkeypatch):
    # A simulator-only installation can still test pairwise calculations and markup.
    pytest.importorskip("gradio")
    # Make the root-level Gradio entry point importable by the standalone pytest runner.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from app import inspect_chart_point

    # Return the function bound to the interactive chart.
    return inspect_chart_point


# Recreate the identity-bearing event sent when a visitor activates a chart point.
def chart_event(rank, pattern_id, selection=SELECTION):
    import gradio as gr

    # Package run controls separately so stale events can be detected even if a rank is still valid.
    seed, method, budget = selection
    # Send the payload through Gradio's actual event-data wrapper.
    return gr.EventData(None, {"seed": seed, "method": method, "budget": budget, "rank": rank, "pattern_id": pattern_id})


# Repeated point activations must expose distinct measured contributions in the same inspector.
def test_chart_click_updates_the_measured_inspector(trace, chart_handler):
    # Move between nearby points and then jump to a later one to catch off-by-one errors.
    for rank in (2, 1, 20):
        # Obtain the simulation row by its one-based rank.
        row = trace.iloc[rank - 1]
        # Check the callback that receives both series' clicks, using a real verified session.
        panel, selected = chart_handler(*SELECTION, (SELECTION, trace), chart_event(rank, int(row["pattern_id"])))
        # Both the persistent selection and every displayed signal and fault value belong to this point.
        assert selected == (SELECTION, rank) and panel == render_inspector(rank, row["pattern_id"], row["inputs"], row)


# Prevent clicks from earlier control values or mismatched identities from changing the inspector.
def test_chart_click_requires_matching_run_and_identity(trace, chart_handler):
    import gradio as gr

    # Different budgets can share the same first rank and candidate ID.
    short = (19081001, "rare_logistic", 10)
    # Build a valid event once so the missing and stale live-run cases isolate that one condition.
    current_event = chart_event(1, 859)
    # Keep the verified run, with its selection key, together for valid-session cases.
    live_run = (SELECTION, trace)
    # These invalid events cover a mismatched ID, rank and a delayed click from different controls.
    for event in (chart_event(1, 190), chart_event(0, 859), chart_event(51, 859), chart_event(1, 859, short)):
        # A stale point may never change either the panel or the persisted selection.
        assert chart_handler(*SELECTION, live_run, event) == (gr.skip(), gr.skip())
    # Ignore an event if the user has not yet completed this particular run.
    for stale_run in (None, (short, trace.head(10))):
        # Keep the blind inspector intact until actual matching measurements exist.
        assert chart_handler(*SELECTION, stale_run, current_event) == (gr.skip(), gr.skip())


# These partitions were obtained by comparing the full fault identities from the deductive simulator.
@pytest.mark.parametrize("ranks,counts", [((1, 2), (622, 449, 566, 1637)), ((2, 1), (566, 449, 622, 1637)), ((4, 20), (869, 197, 198, 1264))])
# Test arbitrary candidate pairs, including cases where earlier third-party detections affect prefix totals.
def test_pair_comparison_reports_exclusive_shared_and_union_faults(trace, ranks, counts):
    # Fetch the candidates in the same A/B order the visitor selected.
    first, second = (trace.iloc[rank - 1] for rank in ranks)
    # Render the measured comparison for these exact ordered candidates.
    text = visible_text(render_pattern_pair(SELECTION[0], first, second, verified=True))
    # Separate first-only, shared, second-only and combined coverage in their displayed order.
    first_only, shared, second_only, union = counts
    # The exclusive labels must switch when the user reverses the pair.
    for label, count in [(f"Only {first['pattern_id']}", first_only), ("Both patterns", shared), (f"Only {second['pattern_id']}", second_only)]:
        # Match the numeric value immediately after its label so the test catches swapped series.
        assert f"{label} {count:,}" in text
    # Check the overall distinct count separately to catch accidental summation with duplicates.
    assert f"{union:,} distinct faults" in text


# Input differences are available before verification, whereas simulated overlap requires a run.
def test_pair_input_differences_are_available_before_verification(trace):
    # Compare the same pair before and after simulation to keep its identities and input order fixed.
    first, second = trace.iloc[0], trace.iloc[1]
    # The initial input-only comparison must let a visitor discover how the pair differs.
    markup = render_pattern_pair(SELECTION[0], first, second, verified=False)
    # Read the visible summary separately from the individual pin labels.
    text = visible_text(markup)
    # These candidates have different bits on exactly fifteen c1908 input pins.
    assert "15 of 33 pins differ" in text
    # Read every named pin's accessible label in the benchmark's input declaration order.
    tiles = re.findall(r'aria-label="Pin (\d+), pattern 859 drives ([01]), pattern 190 drives ([01])"', markup)
    # Rendering both ordered vectors exactly also checks which value the comparison assigns to A or B.
    assert "".join(a for _, a, _ in tiles) == first["inputs"] and "".join(b for _, _, b in tiles) == second["inputs"]
    # Check the actual highlighted pin IDs so a styling error cannot mark two equal bits as different.
    highlighted = re.findall(r'class="pp-pin pp-diff" aria-label="Pin (\d+),', markup)
    # These independently enumerated c1908 pins change between this pair of vectors.
    assert highlighted == ["4", "19", "31", "40", "46", "49", "56", "63", "66", "76", "79", "82", "88", "91", "94"]
    # Ask for the live simulation while withholding measurements before the visitor runs it.
    assert "Simulate the selected patterns" in text and "Both patterns 449" not in text


# Selecting a candidate twice or using a budget of one requires a second distinct selection.
def test_pair_requires_two_distinct_candidates(trace):
    # Use a genuine ranked row for the first pin and optionally for the second.
    row = trace.iloc[0]
    # Neither missing nor duplicate candidates make a distinct two-pattern comparison.
    for second in (None, row):
        # Render the request even if the active prefix has already been simulated.
        text = visible_text(render_pattern_pair(SELECTION[0], row, second, verified=True))
        # Guide the user to a distinct selection without showing stale overlap from a prior pair.
        assert "Choose two different patterns" in text and "Both patterns" not in text
