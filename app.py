"""Gradio walkthrough of the held-out c1908 pattern-ranking experiment."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from dft_effectiveness.demo import (
    BUDGETS,
    POOL_SEEDS,
    pattern_features,
    rank_patterns,
    recorded_comparison,
    recorded_runtime_table,
    verify_patterns,
)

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


# Show a few interpretable values calculated from this specific pattern's healthy signals.
def feature_view(pattern_id, bits):
    # Evaluate the actual vector in the order declared by the benchmark.
    values = pattern_features(bits)
    # Format fractions as percentages of the corresponding groups of signals.
    return (
        # Identify the candidate even if the visitor sorts or scrolls the ranking table.
        f"**Pattern {pattern_id}** · Signals at logic one in the fault-free circuit\n\n"
        # Display the three groups side by side for a quick comparison.
        "| Input bits | Gate outputs | Primary outputs |\n|---:|---:|---:|\n"
        # Show each measured fraction under the matching group heading.
        f"| {values['input_one_fraction']:.1%} | {values['gate_output_one_fraction']:.1%} | {values['output_one_fraction']:.1%} |"
    # Finish the feature readout.
    )


# Inspect the actual clicked row, including after a visitor sorts the table.
def inspect_pattern(event: gr.SelectData):
    # The first three displayed columns are rank, pattern ID and the full input string.
    return feature_view(event.row_value[1], event.row_value[2])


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
    # Return the explanation and the healthy values for the initially highlighted candidate.
    return EXPLANATIONS[method], ranks, feature_view(first["pattern_id"], first["inputs"])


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


# Assemble the app with its own export directory and callbacks.
def build_demo():
    # Keep CSVs outside the checkout and release them with the app instance.
    exports = TemporaryDirectory(prefix="c1908-traces-")
    # Start at the exact pool, method and budget used in the walkthrough.
    initial = (POOL_SEEDS[0], "rare_logistic", 50)
    # Score the opening selection without evaluating any candidate faults.
    explanation, ranks, features = ranking_view(*initial)

    # Run real fault simulation and assemble all outputs from that same trace.
    def simulate_selection(seed, method, budget):
        # Verify the prefix using the same immutable candidate pool and ranking.
        trace = verify_patterns(seed, method, budget)
        # Use the last cumulative union for the summary above the chart.
        last = trace.iloc[-1]
        # Label the displayed results with the exact controls used for this run.
        heading = f"**{last['cumulative_total']:,} distinct faults · {last['cumulative_rare']:,} rare**  \n{len(trace)} patterns · {METHOD_NAMES[method]} · pool {seed}"
        # Give downloads an informative name even when saved outside the app.
        path = Path(exports.name) / f"c1908-{seed}-{method}-{budget}.csv"
        # Preserve the experimental identity and full model precision in the export.
        trace.assign(circuit="c1908", pool_seed=seed, method=method).to_csv(path, index=False)
        # Reveal the verified trace and move the visitor directly to its results.
        return gr.Tabs(selected="live"), gr.Column(visible=True), heading, coverage_figure(trace), trace, str(path)

    # Refresh all selection-dependent views together when any control changes.
    def change_selection(seed, method, budget):
        # Refresh the scores, inspected pattern and published measurements for these inputs.
        predictions = ranking_view(seed, method, budget)
        # Give visitors a new instruction after a previous live result is hidden.
        prompt = "Simulate this selection to measure its coverage."
        # Replace the prediction and recorded comparison, and hide the preceding live run.
        return *predictions, comparison_view(seed, budget), gr.Tabs(selected="ranking"), gr.Column(visible=False), prompt

    # Expire Gradio's copies of old downloadable files during longer-running sessions.
    with gr.Blocks(title="c1908 pattern ranking", analytics_enabled=False, delete_cache=(3600, 86400)) as demo:
        # Identify the benchmark and the decision the controls address.
        gr.Markdown("# c1908 pattern ranking\nChoose which of 1,000 candidate patterns to simulate on the held-out c1908 circuit.")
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
        # Use separate panels for predictions, live detections and previously recorded measurements.
        with gr.Tabs(selected="ranking") as tabs:
            # Show the actual ordering before the visitor reveals its coverage.
            with gr.Tab("Ranked patterns", id="ranking"):
                # Explain the units and input features for the selected strategy.
                description = gr.Markdown(explanation)
                # Display a scrollable, selectable table of ranked candidates.
                ranking = gr.Dataframe(value=ranks, label="Candidate ranking · select a row to inspect its features", interactive=False, max_height=310)
                # Show the selected pattern's interpretable healthy features.
                inspection = gr.Markdown(features)
            # Provide a clearly labeled live verification panel.
            with gr.Tab("Live simulation", id="live"):
                # Display the instruction until an actual simulation completes.
                status = gr.Markdown("Simulate this selection to measure its coverage.")
                # Reveal the chart and the per-pattern increments only after simulation.
                with gr.Column(visible=False) as results:
                    # Summarize the actual distinct-count trace as a step chart.
                    plot = gr.Plot(label="Verified cumulative coverage", format="png")
                    # Keep all rows available for inspecting the exact gains.
                    verified = gr.Dataframe(label="Verified selection trace", interactive=False, max_height=280)
                    # Export this live run for independent inspection.
                    download = gr.DownloadButton("Download selection trace (CSV)")
            # Let visitors compare methods even before running a new simulation.
            with gr.Tab("Recorded experiment", id="recorded"):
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
        ranking_outputs = [description, ranking, inspection, comparison, tabs, results, status]
        # Recompute the presentation after a visitor edits any one of the three controls.
        gr.on([control.input for control in controls], change_selection, controls, ranking_outputs, api_name="rank", concurrency_id="c1908")
        # Pass the actual clicked pattern through Gradio's row selection metadata.
        ranking.select(inspect_pattern, outputs=inspection, api_visibility="private", concurrency_id="c1908")
        # Run the simulator only on explicit request.
        simulate.click(simulate_selection, controls, [tabs, results, status, plot, verified, download], api_name="simulate", concurrency_id="c1908")
    # Expose the assembled app to the local entry point and integration checks.
    return demo


# Launch the app when the checkout or the Space runs this file directly.
if __name__ == "__main__":
    # Recognize the current and original environment variable for a hosted Space.
    space_id = os.environ.get("HF_SPACE_ID") or os.environ.get("SPACE_ID")
    # Listen for the Space's proxy inside its container and keep local runs on loopback.
    host = "0.0.0.0" if space_id else "127.0.0.1"
    # Start the same interface and use the local or hosted endpoint for direct access.
    build_demo().launch(server_name=host, share=False, theme=gr.themes.Base(primary_hue="teal", font=["Inter", "system-ui", "sans-serif"]))
