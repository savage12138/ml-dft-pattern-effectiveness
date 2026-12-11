"""Gradio walkthrough of the held-out c1908 pattern-ranking experiment."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from dft_effectiveness.coverage_chart import (
    CHART_CSS,
    CHART_JS,
    SYNC_CHART_JS,
    render_coverage_chart,
)
from dft_effectiveness.demo import (
    BUDGETS,
    POOL_SEEDS,
    rank_patterns,
    recorded_comparison,
    recorded_runtime_table,
    verify_patterns,
)
from dft_effectiveness.inspector import (
    INSPECTOR_CSS,
    RANK_HIGHLIGHT_JS,
    render_inspector,
)
from dft_effectiveness.pattern_pair import PAIR_CSS, render_pattern_pair

# Give each selector its report name wherever it appears in the app.
METHOD_NAMES = {
    # The classifier scores whether a candidate detects any reference-defined rare fault.
    "rare_logistic": "Rare-fault classifier",
    # These two regressors estimate the fraction of all modeled faults detected by one pattern.
    "ridge": "Ridge regression", "tree": "Shallow tree",
    # The deterministic baselines provide real individual orders.
    "diversity": "Input diversity", "random": "Random (seed 0)",
    # The published comparison also includes a descriptive mean over multiple orders.
    "random_30": "Random (30-order mean)",
# Finish the display names.
}
# Explain what visitors can infer from the selected ordering.
EXPLANATIONS = {
    # The balanced classifier produces a ranking score using all healthy and structural features.
    "rare_logistic": "Higher scores rank patterns more likely to detect at least one rare fault. The classifier uses 35 circuit and fault-free logic features.",
    # Both regressors use the same inexpensive input feature.
    "ridge": "Ridge estimates the fraction of modeled faults detected by one pattern from the fraction of input bits set to one.",
    # The tree groups candidates into leaves using input density.
    "tree": "The shallow tree estimates the fraction of modeled faults detected by one pattern from the fraction of input bits set to one.",
    # Farthest-first selection works directly on binary vectors.
    "diversity": "Each next pattern maximizes its minimum Hamming distance from the patterns already selected.",
    # The timed random baseline can be regenerated from its fixed shuffle seed.
    "random": "Seed 0 shuffles the candidates into a reproducible random order.",
# Finish the selector descriptions.
}

# Style the ranked row and synchronize chart colors with Gradio's active theme.
DEMO_CSS = """
#dft-ranks [role="row"][aria-current="true"] [role="gridcell"] {
    background: color-mix(in srgb, var(--color-accent, #138476) 16%, var(--block-background-fill, white));
}
#dft-ranks [role="row"][aria-current="true"] [aria-colindex="1"] {
    box-shadow: inset 3px 0 var(--color-accent, #138476); font-weight: bold;
}
#dft-coverage-chart { color-scheme: light; }
.dark #dft-coverage-chart { color-scheme: dark; }
"""

# Reveal the selected details if a narrow layout or the expanded trace places them off screen.
REVEAL_INSPECTOR = """() => {
    const panel = document.getElementById("dft-pattern-inspector");
    if (!panel) return;
    const y = panel.getBoundingClientRect().top;
    if (y < -80 || y > window.innerHeight * 0.65) panel.scrollIntoView({block: "start"});
}"""


# Inspect an original candidate even if the visitor has sorted the visible table.
def inspect_pattern(seed, method, budget, live_run, event: gr.SelectData):
    # Identify the pool and ordering for which the visitor requested these details.
    selection = (seed, method, budget)
    # Use the rank, candidate ID and complete bit string carried by the clicked row.
    clicked = event.row_value
    # Ignore header or empty selections without changing the current inspector.
    if not clicked or len(clicked) < 3:
        # Keep both the visible panel and its session selection.
        return gr.skip(), gr.skip()
    # A sorted screen position can differ from the original one-based rank.
    rank = int(clicked[0])
    # Discard a delayed click from a longer prefix.
    if not 1 <= rank <= budget:
        # Preserve the inspector for the newly selected budget.
        return gr.skip(), gr.skip()
    # Retrieve the exact candidate from the cached label-independent ranking.
    row = rank_patterns(*selection).iloc[rank - 1]
    # Ignore a delayed click when its ID or input vector belongs to a different ranking.
    if int(clicked[1]) != row["pattern_id"] or clicked[2] != row["inputs"]:
        # Keep the selection associated with the currently displayed controls.
        return gr.skip(), gr.skip()
    # Read a measurement only from a live run made on these exact controls in this session.
    contribution = live_run[1].iloc[rank - 1] if live_run is not None and live_run[0] == selection else None
    # Keep the clicked rank so simulating the prefix preserves the visitor's focus.
    return render_inspector(rank, row["pattern_id"], row["inputs"], contribution), (selection, rank)


# Inspect a live coverage point after checking the pool, ranking and pattern identity.
def inspect_chart_point(seed, method, budget, live_run, event: gr.EventData):
    # Match the browser's point and the session's verified trace to the current controls.
    selection = (seed, method, budget)
    # Only completed simulations have points that can open a measured inspector.
    if live_run is None or live_run[0] != selection:
        # Ignore a delayed click after the visitor changes the controls.
        return gr.skip(), gr.skip()
    # Custom chart events name the complete run that drew the selected point.
    data = event._data
    # Ignore an empty click or a point from another run, even if the same rank exists.
    if not isinstance(data, dict) or (data.get("seed"), data.get("method"), data.get("budget")) != selection:
        # Preserve the current inspector when the old chart no longer matches.
        return gr.skip(), gr.skip()
    # Use the original one-based rank to look up the simulator's own record.
    rank = data.get("rank")
    # Axis ticks and random reference markers do not identify a simulated pattern.
    if type(rank) is not int or not 1 <= rank <= len(live_run[1]):
        # Keep the previously inspected candidate in view.
        return gr.skip(), gr.skip()
    # Recover both the input bits and contribution from this run, independently of the browser.
    row = live_run[1].iloc[rank - 1]
    # Verify that the reported point belongs to the original pool candidate at this rank.
    if data.get("pattern_id") != row["pattern_id"]:
        # A mismatched point must not change which candidate the visitor sees.
        return gr.skip(), gr.skip()
    # Use the same inspector and session selection as a click in the ranked table.
    return render_inspector(rank, row["pattern_id"], row["inputs"], row), (selection, rank)


# Build the prediction view for one of the five frozen candidate pools.
def ranking_view(seed, method, budget):
    # Get only label-independent predictions and the selected prefix.
    ranks = rank_patterns(seed, method, budget)
    # Start with the highest-ranked candidate selected for feature inspection.
    first = ranks.iloc[0]
    # Present baseline orders without a model score column.
    if method in ("diversity", "random"):
        # The ordering algorithm already supplies all baseline information.
        ranks = ranks.drop(columns="score")
    # Name classification and regression outputs in their own units.
    score_name = "Rare-hit score" if method == "rare_logistic" else "Predicted fault fraction"
    # Keep the input string intact so leading zeros remain visible.
    ranks = ranks.rename(columns={"rank": "Rank", "pattern_id": "Pattern ID", "inputs": "Input bits", "score": score_name})
    # Open the inspector on the highest-ranked candidate before any fault simulation.
    return EXPLANATIONS[method], ranks, render_inspector(1, first["pattern_id"], first["inputs"])


# Display measured comparisons for one exact pool and checkpoint.
def comparison_view(seed, budget):
    # Read the experiment's versioned observations for this selection.
    frame = recorded_comparison(seed, budget)
    # Use the same human-readable method names as the ranking selector.
    frame["method"] = frame["method"].map(METHOD_NAMES)
    # Show only the precision supported by the measurements in this compact table.
    frame = frame.round({"total": 2, "rare": 2, "wall_seconds": 3})
    # Identify the units and distinguish replay wall time from browser response time.
    return frame.rename(columns={"method": "Method", "total": "Total faults", "rare": "Rare faults", "wall_seconds": "Recorded wall time (s)"})


# Draw the distinct coverage of every selected prefix, including the origin.
def coverage_figure(trace):
    # Use a standalone figure so requests never share matplotlib's current axes.
    figure = Figure(figsize=(8, 3.7), layout="constrained")
    # Show both series in the same unit and let readers compare their shapes.
    axes = figure.subplots()
    # Every prefix adds one actual simulated candidate.
    prefixes = [0, *trace["rank"]]
    # Mark the increments only when the next pattern has completed.
    for key, label, color in [("cumulative_total", "All faults", "#126959"), ("cumulative_rare", "Rare faults", "#a34b21")]:
        # Start the cumulative union at zero detections.
        axes.step(prefixes, [0, *trace[key]], where="post", label=label, color=color, linewidth=2)
    # Give the horizontal axis whole-pattern ticks even for a budget of one.
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Pin zero on both axes and show the final pattern on the scale.
    axes.set(xlabel="Patterns simulated", ylabel="Distinct faults detected", xlim=(0, len(trace)), ylim=(0, None))
    # Add horizontal reference lines behind the two series.
    axes.grid(axis="y", alpha=0.2)
    # Keep the two series identifiable without relying on the summary table.
    axes.legend()
    # Return the figure to Gradio for rendering.
    return figure


# Choose the first two candidates when the visitor opens a new ranking.
def pair_defaults(selection):
    # Offer exactly the candidates in the visible prefix, in rank order.
    frame = rank_patterns(*selection)
    # Each label carries both identities, while its submitted value is the candidate ID.
    choices = [(f"Pattern {row.pattern_id} · rank {row.rank}", row.pattern_id) for row in frame.itertuples()]
    # Open on the first two candidates, leaving the second blank for a one-pattern run.
    first = frame.iloc[0]
    # A one-pattern budget has no second candidate.
    second = frame.iloc[1] if len(frame) > 1 else None
    # Use native integers as the Gradio dropdown values.
    second_id = int(second["pattern_id"]) if second is not None else None
    # Set both dropdown defaults and show the corresponding healthy inputs before simulation.
    return choices, int(first["pattern_id"]), second_id, render_pattern_pair(selection[0], first, second, verified=False)


# Resolve dropdown IDs against the current pool and show measurements only for this verified run.
def compare_candidates(seed, method, budget, first_id, second_id, live_run):
    # Use the same experiment identity as the chart and inspector.
    selection = (seed, method, budget)
    # Look up both choices by the candidate ID printed in their labels.
    rows = rank_patterns(*selection).set_index("pattern_id", drop=False)
    # A missing choice can occur at a one-pattern budget or while the controls are being reset.
    first = rows.loc[first_id] if first_id in rows.index else None
    # Resolve the second candidate independently so any pair in the active prefix can be used.
    second = rows.loc[second_id] if second_id in rows.index else None
    # The complete detector sets, rather than prefix increments, determine the pair overlap.
    return render_pattern_pair(seed, first, second, verified=live_run is not None and live_run[0] == selection)


# Compare the inspected pattern with the candidate immediately ahead of it in the ranking.
def compare_previous(seed, method, budget, selected, live_run):
    # Reject selections from an older ordering or a rank without a predecessor.
    if selected is None or selected[0] != (seed, method, budget) or not 2 <= selected[1] <= budget:
        # Keep the current tab, both choices, and their displayed measurements.
        return (gr.skip(),) * 4
    # Retrieve the two adjacent ranked rows using the inspector's one-based rank.
    first, second = rank_patterns(seed, method, budget).iloc[selected[1] - 2:selected[1]]["pattern_id"]
    # Update the pair controls together before revealing the comparison.
    return gr.Tabs(selected="pair"), int(first), int(second), compare_candidates(seed, method, budget, first, second, live_run)


# Assemble the app with its own export directory and callbacks.
def build_demo():
    # Keep CSVs outside the checkout and release them with the app instance.
    exports = TemporaryDirectory(prefix="c1908-traces-")
    # Start at the exact pool, method and budget used in the walkthrough.
    initial = (POOL_SEEDS[0], "rare_logistic", 50)
    # Score the opening selection without evaluating any candidate faults.
    explanation, ranks, features = ranking_view(*initial)
    # Make the first pair available for inspection before the fault simulation.
    pair_choices, initial_a, initial_b, initial_pair = pair_defaults(initial)

    # Run real fault simulation and assemble all outputs from that same trace.
    def simulate_selection(seed, method, budget, selected):
        # Record the complete run identity with the trace so it can be used on later clicks.
        selection = (seed, method, budget)
        # Verify the prefix using the same immutable candidate pool and ranking.
        trace = verify_patterns(seed, method, budget)
        # Use the last cumulative union for the summary above the chart.
        last = trace.iloc[-1]
        # Label the displayed results with the exact controls used for this run.
        heading = f"**{last['cumulative_total']:,} distinct faults · {last['cumulative_rare']:,} rare**  \n{len(trace)} patterns · {METHOD_NAMES[method]} · pool {seed}"
        # Compare equal budgets on exactly the same pool using the published seed-zero baseline.
        reference = recorded_comparison(seed, budget).set_index("method").loc["random"]
        # Report the baseline only when it is a different ordering from the one being simulated.
        if method != "random":
            # Pair the measured random result with this exact candidate pool and budget.
            heading += f"  \nRecorded random order (seed 0) found {reference['total']:,.0f} distinct faults, including {reference['rare']:,.0f} rare, at this budget."
        # Keep the inspected candidate selected across simulation, including on repeated runs.
        rank = selected[1] if selected is not None and selected[0] == selection else 1
        # The stored one-based rank identifies the pattern in the complete detector trace.
        current = trace.iloc[rank - 1]
        # Attach that exact pattern's observed fault contribution to its healthy signal details.
        panel = render_inspector(rank, current["pattern_id"], current["inputs"], current)
        # Give downloads an informative name even when saved outside the app.
        path = Path(exports.name) / f"c1908-{seed}-{method}-{budget}.csv"
        # Preserve the experimental identity and full model precision in the export.
        trace.assign(circuit="c1908", pool_seed=seed, method=method).to_csv(path, index=False)
        # Keep the plot, trace and file in their original public API positions.
        summary = gr.skip(), gr.Column(visible=True), heading, coverage_figure(trace), trace, str(path)
        # Reveal the live chart and retain its complete trace for row inspection in this session.
        return *summary, panel, (selection, trace), render_coverage_chart(selection, trace, rank), gr.Column(visible=True)

    # Refresh all selection-dependent views together when any control changes.
    def change_selection(seed, method, budget):
        # Refresh the scores, inspected pattern and published measurements for these inputs.
        predictions = ranking_view(seed, method, budget)
        # Give visitors a new instruction after a previous live result is hidden.
        prompt = "Simulate this selection to measure its coverage."
        # Refresh the pair controls and remove measurements made on the previous selection.
        choices, a, b, pair = pair_defaults((seed, method, budget))
        # Reset inspection to the first rank and discard observations for the previous controls.
        reset = gr.Tabs(selected="ranking"), gr.Column(visible=False), prompt, ((seed, method, budget), 1), None
        # Replace both dropdown lists as one update when the selected pool or prefix changes.
        selectors = gr.Dropdown(choices=choices, value=a), gr.Dropdown(choices=choices, value=b, interactive=b is not None)
        # Return the refreshed ranking, cleared trace and healthy comparison together.
        return *predictions, comparison_view(seed, budget), *reset, gr.Column(visible=False), *selectors, pair

    # Expire Gradio's copies of old downloadable files during longer-running sessions.
    with gr.Blocks(title="c1908 pattern ranking", analytics_enabled=False, delete_cache=(3600, 86400)) as demo:
        # Identify the benchmark and the decision the controls address.
        gr.Markdown("# c1908 pattern ranking\nExplore how a 33-bit test pattern moves through the circuit, then simulate a ranked selection to see which faults it detects.")
        # Keep each visitor's selected candidate and simulation trace independent.
        selected = gr.State(value=(initial, 1))
        # An empty trace means this visitor has yet to simulate the current prefix.
        live_run = gr.State(value=None)
        # Keep selection controls together above the ranking and its verification.
        with gr.Row():
            # Each seed identifies an independent pool of 1,000 original 33-bit vectors.
            seed = gr.Dropdown(list(POOL_SEEDS), value=initial[0], label="Candidate pool (seed)", filterable=False)
            # Baseline and learned selectors use the same candidate population.
            choices = [(label, key) for key, label in METHOD_NAMES.items() if key in EXPLANATIONS]
            # Let the visitor choose one complete ordering to inspect and verify.
            method = gr.Dropdown(choices, value=initial[1], label="Ranking method", filterable=False)
            # Limit comparisons to the budgets actually measured in the report.
            budget = gr.Dropdown(list(BUDGETS), value=initial[2], label="Pattern budget", filterable=False)
        # Put the verification action next to the controls that define its inputs.
        simulate = gr.Button("Simulate selected patterns", variant="primary")
        # Keep the interactive inspection workflow separate from previously recorded measurements.
        with gr.Tabs(selected="ranking") as tabs:
            # Let visitors select and measure a candidate without losing their place in the ranking.
            with gr.Tab("Explore patterns", id="ranking", elem_id="dft-explore"):
                # Explain the units and input features for the selected strategy.
                description = gr.Markdown(explanation)
                # Once simulated, put the coverage curve above the tables it controls.
                with gr.Column(visible=False) as results:
                    # Report the measured endpoint and the same-budget random comparison.
                    status = gr.Markdown()
                    # Points in the live chart open individual patterns and their contributions.
                    chart = gr.HTML("", css_template=CHART_CSS, js_on_load=CHART_JS, apply_default_css=False, elem_id="dft-coverage-chart")
                    # Continue providing a static plot to clients of the original simulation API.
                    plot = gr.Plot(visible=False, format="png")
                # Stack the inspector below the ranking when the browser is too narrow for two columns.
                with gr.Row(equal_height=False):
                    # Keep rank and candidate ID in view while scrolling the ranked prefix.
                    with gr.Column(scale=4, min_width=290):
                        # The inspector displays the complete 33-bit pattern for any selected row.
                        ranking = gr.Dataframe(value=ranks, label="Ranked candidates · select a row", interactive=False, max_height="clamp(210px, 40vh, 380px)", max_chars=16, elem_id="dft-ranks")
                    # Give the input bits, signal groups and contribution enough room to read together.
                    with gr.Column(scale=6, min_width=350):
                        # Use the scoped inspector styles on both desktop and mobile.
                        inspection = gr.HTML(features, css_template=INSPECTOR_CSS, js_on_load=RANK_HIGHLIGHT_JS, apply_default_css=False, elem_id="dft-pattern-inspector")
                        # A visitor can carry the inspected row directly into the pair comparison.
                        previous = gr.Button("Compare with previous pattern", interactive=False)
                # Show downloadable and tabular results below the inspector after verification.
                with gr.Column(visible=False) as trace_details:
                    # Export this live run for independent inspection.
                    download = gr.DownloadButton("Download selection trace (CSV)")
                    # Offer the full measured trace for readers who want every per-pattern value.
                    with gr.Accordion("Verified selection trace", open=False):
                        # Selecting a trace row opens the same pattern as selecting its original rank.
                        verified = gr.Dataframe(label="Verified selection trace", interactive=False, max_height=280)
            # Compare two candidates from the current ranked selection independently of their order.
            with gr.Tab("Compare two patterns", id="pair"):
                # Offer searchable candidate IDs with their ranks for both sides of the comparison.
                with gr.Row():
                    # The first list starts at rank one when the control selection changes.
                    first_pattern = gr.Dropdown(pair_choices, value=initial_a, label="Pattern A", interactive=True)
                    # The second list starts at rank two when the prefix contains two candidates.
                    second_pattern = gr.Dropdown(pair_choices, value=initial_b, label="Pattern B", interactive=True)
                # Draw aligned pins and the measured partition of faults for the selected pair.
                pair_panel = gr.HTML(initial_pair, css_template=PAIR_CSS, apply_default_css=False)
            # Let visitors compare methods even before running a new simulation.
            with gr.Tab("Recorded experiment", id="recorded", elem_id="dft-recorded"):
                # Explain the fault universe and evaluation-only rarity definition.
                gr.Markdown("### Coverage at the selected budget\n3,816 modeled stuck-at faults. Of these, 857 were detected 1–20 times in an independent sample of 4,096 patterns.")
                # Present only the actual recorded checkpoint for these pool and budget controls.
                comparison = gr.Dataframe(comparison_view(initial[0], initial[2]), label="Recorded coverage and deployment time", interactive=False)
                # Clarify the blank timing cell for the descriptive random-order mean.
                gr.Markdown("Random coverage is averaged over 30 orders in the mean row. Only seed 0 was timed.")
                # Explain the separate retrospective engineering endpoint used in the published report.
                gr.Markdown("### Runtime to matched coverage\nFive-pool means at 95% of each pool’s achievable total coverage. The criterion requires at least 10% fewer patterns and lower mean wall time than timed random seed 0.")
                # Keep the five-pool comparison independent of the selected individual pool.
                runtime = recorded_runtime_table().replace({"Method": METHOD_NAMES})
                # Present the reported five-pool means with the same method labels as the other views.
                gr.Dataframe(runtime, label="Recorded five-pool means", interactive=False)
        # Use the same selector inputs for ranking and simulation.
        controls = [seed, method, budget]
        # Serialize long operations so later selections clear earlier simulation results.
        ranking_outputs = [description, ranking, inspection, comparison, tabs, results, status, selected, live_run, trace_details, first_pattern, second_pattern, pair_panel]
        # Recompute the presentation after a visitor edits any one of the three controls.
        gr.on([control.input for control in controls], change_selection, controls, ranking_outputs, api_name="rank", concurrency_id="c1908")
        # Provide the current controls and this visitor's last completed simulation on every row click.
        inspector_inputs = [*controls, live_run]
        # Respond to selections from the ranking and the optional complete trace.
        inspected = gr.on([ranking.select, verified.select], inspect_pattern, inspector_inputs, [inspection, selected], api_visibility="private", concurrency_id="c1908")
        # Validate point identity against the measured trace before updating the same inspector.
        point = chart.click(inspect_chart_point, inspector_inputs, [inspection, selected], api_visibility="private", concurrency_id="c1908")
        # Enable adjacent comparison only when the inspected pattern has a predecessor.
        selected.change(lambda value: gr.Button(interactive=value[1] > 1), selected, previous, api_visibility="private")
        # Keep the trace, CSV and plot in their established API order.
        simulation_outputs = [tabs, results, status, plot, verified, download, inspection, live_run, chart, trace_details]
        # Run the simulator only on explicit request.
        simulated = simulate.click(simulate_selection, [*controls, selected], simulation_outputs, api_name="simulate", concurrency_id="c1908")
        # Read both chosen candidate IDs and only this session's verified trace.
        pair_inputs = [*controls, first_pattern, second_pattern, live_run]
        # Recompute the pair when either dropdown changes or a simulation completes.
        gr.on([first_pattern.input, second_pattern.input], compare_candidates, pair_inputs, pair_panel, api_visibility="private", concurrency_id="c1908")
        # Preserve a hand-picked pair when adding the measured fault counts after simulation.
        simulated.success(compare_candidates, pair_inputs, pair_panel, api_visibility="private", concurrency_id="c1908")
        # Open the live results when simulation is requested from the recorded measurements.
        simulated.success(fn=None, js="""() => {
            if (document.getElementById("dft-recorded-button")?.getAttribute("aria-selected") === "true") {
                document.getElementById("dft-explore-button")?.click();
            }
        }""", queue=False, api_visibility="private")
        # Open adjacent ranks directly from either a table or chart inspection.
        previous.click(compare_previous, [*controls, selected, live_run], [tabs, first_pattern, second_pattern, pair_panel], api_visibility="private", concurrency_id="c1908")
        # Keep the chart marker aligned with the selected row when browsing either table.
        inspected.success(fn=None, js=SYNC_CHART_JS, queue=False, api_visibility="private")
        # Bring the inspector into view after selecting a candidate from a table or the chart.
        for event in (inspected, point):
            # Scroll only when the selected details are outside the visitor's reading area.
            event.success(fn=None, js=REVEAL_INSPECTOR, queue=False, api_visibility="private")
    # Expose the assembled app to the local entry point and integration checks.
    return demo


# Launch the app from a local checkout or hosted container.
if __name__ == "__main__":
    # Recognize the current and original environment variable for a hosted Space.
    space_id = os.environ.get("HF_SPACE_ID") or os.environ.get("SPACE_ID")
    # Spaces listen on all interfaces. Elsewhere Gradio honors GRADIO_SERVER_NAME and defaults to loopback.
    host = "0.0.0.0" if space_id else None
    # Start the same interface and use the local or hosted endpoint for direct access.
    build_demo().launch(server_name=host, share=False, css=DEMO_CSS, theme=gr.themes.Base(primary_hue="teal", font=["Inter", "system-ui", "sans-serif"]))
