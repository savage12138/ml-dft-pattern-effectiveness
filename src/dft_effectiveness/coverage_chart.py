"""Interactive step chart of verified c1908 coverage and published random checkpoints."""

import json
from functools import lru_cache
from html import escape

from dft_effectiveness.demo import BUDGETS, POOL_SEEDS, recorded_comparison

# Keep the chart legible in the same light and dark themes as the pattern inspector.
CHART_CSS = """
.dft-coverage {
    --line: var(--border-color-primary, #cad8d5);
    --text: var(--body-text-color, #172c2a);
    --muted: var(--body-text-color-subdued, #536763);
    --surface: var(--block-background-fill, #fff);
    --tint: var(--background-fill-secondary, #f3f7f5);
    --series: light-dark(#13756a, #69d8c2);
    --baseline: light-dark(#965026, #f4ad77);
    border: 1px solid var(--line); border-radius: 14px; padding: 14px 18px;
    background: var(--surface); color: var(--text); font: 14px/1.4 Inter, system-ui, sans-serif;
    font-variant-numeric: tabular-nums;
}
.dft-coverage * { box-sizing: border-box; }
.dft-coverage .dc-heading, .dft-coverage .dc-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 18px; }
.dft-coverage .dc-heading { justify-content: space-between; }
.dft-coverage h2 { margin: 0; font-size: 19px; line-height: 1.2; color: var(--text); }
.dft-coverage .dc-toggle { display: inline-flex; gap: 2px; padding: 3px; border: 1px solid var(--line); border-radius: 8px; }
.dft-coverage .dc-toggle button { padding: 4px 10px; border: 0; border-radius: 5px; cursor: pointer; color: var(--muted); font: inherit; font-size: 13px; }
.dft-coverage .dc-toggle button[aria-pressed=true] { background: #17695f; color: white; }
.dft-coverage .dc-toggle button:focus-visible, .dft-coverage .dc-plot:focus-visible { outline: 2px solid var(--series); outline-offset: 2px; }
.dft-coverage .dc-legend { color: var(--muted); font-size: 12px; margin-top: 8px; }
.dft-coverage .dc-sample { display: inline-block; width: 20px; border-top: 3px solid var(--series); vertical-align: middle; margin-right: 5px; }
.dft-coverage .dc-diamond { display: inline-block; width: 8px; height: 8px; border: 2px solid var(--baseline); transform: rotate(45deg); margin: 0 7px 0 2px; }
.dft-coverage .dc-plot { width: 100%; height: clamp(174px, 25vh, 235px); display: block; margin: 7px 0; overflow: visible; cursor: crosshair; }
.dft-coverage .dc-grid { stroke: var(--line); }
.dft-coverage .dc-tick { fill: var(--muted); font: 11px Inter, system-ui, sans-serif; }
.dft-coverage .dc-axis-name { fill: var(--text); font: 12px Inter, system-ui, sans-serif; }
.dft-coverage .dc-curve { fill: none; stroke: var(--series); stroke-width: 2; stroke-linejoin: round; }
.dft-coverage .dc-area { fill: var(--series); opacity: .09; }
.dft-coverage .dc-point { fill: var(--series); cursor: pointer; }
.dft-coverage .dc-checkpoint { stroke: var(--baseline); fill: var(--surface); stroke-width: 2; }
.dft-coverage .dc-guide { stroke: var(--muted); stroke-dasharray: 3 4; pointer-events: none; }
.dft-coverage .dc-selected { stroke: var(--series); fill: var(--surface); stroke-width: 3; pointer-events: none; }
.dft-coverage .dc-hover { fill: var(--series); pointer-events: none; }
.dft-coverage .dc-readout { margin: 0; padding: 8px 10px; border-radius: 6px; background: var(--tint); color: var(--text); }
.dft-coverage .dc-help { margin: 6px 0 0; font-size: 12px; color: var(--muted); }
"""

# Handle browser gestures locally and send only an explicitly chosen pattern back to Gradio.
CHART_JS = """
let measure = 0;
let section, svg, points, checkpoints, selected, preview, left, right, top, bottom, ceiling;
const number = new Intl.NumberFormat("en-US");
const clampRank = rank => Math.max(1, Math.min(points.length, rank));
const x = rank => left + (right - left) * rank / points.length;
const y = count => bottom - (bottom - top) * count / ceiling;
const coordinate = value => Number(value.toFixed(2));
const get = selector => section.querySelector(selector);

function showRank(rank) {
    preview = clampRank(rank);
    const point = points[preview - 1];
    const current = points[selected - 1];
    const place = (node, at, count) => {
        node.setAttribute("cx", x(at));
        node.setAttribute("cy", y(count));
    };
    place(get(".dc-selected"), selected, current[3 + measure]);
    place(get(".dc-hover"), preview, point[3 + measure]);
    const guide = get(".dc-guide");
    guide.setAttribute("x1", x(preview));
    guide.setAttribute("x2", x(preview));
    const unit = measure ? "rare faults" : "faults";
    const summary = `Rank ${number.format(preview)} · Pattern ${point[0]} · +${number.format(point[1 + measure])} new · ${number.format(point[3 + measure])} distinct ${unit} through this rank`;
    const baseline = checkpoints.find(row => row[0] === preview);
    const note = baseline ? ` · Random at this rank: ${number.format(baseline[1 + measure])}` : "";
    get(".dc-readout").textContent = summary + note;
    svg.setAttribute("aria-valuenow", preview);
    svg.setAttribute("aria-valuetext", summary + note);
}

function draw() {
    if (!section || !svg.clientWidth) return;
    const width = svg.clientWidth, height = svg.clientHeight;
    left = 44; right = width - 17; top = 12; bottom = height - 38;
    const last = points.length, index = 3 + measure;
    const highest = Math.max(1, points[last - 1][index], ...checkpoints.map(row => row[1 + measure]));
    const order = 10 ** Math.floor(Math.log10(highest / 3));
    const tick = Math.max(1, Math.ceil(order * [1, 2, 2.5, 5, 10].find(value => value >= highest / (3 * order))));
    ceiling = Math.ceil(highest / tick) * tick;
    let marks = "";
    for (let value = 0; value <= ceiling; value += tick) {
        const h = coordinate(y(value));
        marks += `<line class="dc-grid" x1="${left}" x2="${right}" y1="${h}" y2="${h}"/>
            <text class="dc-tick" x="${left - 7}" y="${h + 4}" text-anchor="end">${number.format(value)}</text>`;
    }
    const xTicks = Math.min(last, width < 315 ? 2 : 5);
    for (let i = 0; i <= xTicks; i++) {
        const rank = Math.round(i * last / xTicks);
        marks += `<text class="dc-tick" x="${coordinate(x(rank))}" y="${bottom + 15}" text-anchor="middle">${number.format(rank)}</text>`;
    }
    marks += `<text class="dc-axis-name" x="${(left + right) / 2}" y="${height - 2}" text-anchor="middle">Patterns simulated</text>`;
    let curve = `M${left},${bottom}`, dots = "";
    points.forEach((point, offset) => {
        const rank = offset + 1, cx = coordinate(x(rank)), cy = coordinate(y(point[index]));
        curve += `H${cx}V${cy}`;
        if (last <= 100) dots += `<circle class="dc-point" data-rank="${rank}" aria-label="Inspect rank ${rank}, pattern ${point[0]}" cx="${cx}" cy="${cy}" r="2.8"/>`;
    });
    marks += `<path class="dc-area" d="${curve}V${bottom}Z"/><path class="dc-curve" d="${curve}"/>${dots}`;
    for (const checkpoint of checkpoints) {
        const cx = coordinate(x(checkpoint[0])), count = checkpoint[1 + measure], cy = coordinate(y(count));
        marks += `<path class="dc-checkpoint" data-rank="${checkpoint[0]}" d="M${cx},${cy - 4.5}l4.5,4.5 -4.5,4.5 -4.5,-4.5Z"><title>Recorded random order at ${checkpoint[0]}: ${number.format(count)} ${measure ? "rare faults" : "distinct faults"}</title></path>`;
    }
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.innerHTML = marks + `<line class="dc-guide" y1="${top}" y2="${bottom}"/><circle class="dc-selected" r="5.5"/><circle class="dc-hover" r="2.5"/>`;
    section.querySelectorAll("button[data-measure]").forEach(button => {
        button.setAttribute("aria-pressed", String(Number(button.dataset.measure) === measure));
    });
    showRank(preview);
}

function commit(rank) {
    selected = clampRank(rank);
    showRank(selected);
    trigger("click", {seed: Number(section.dataset.seed), method: section.dataset.method,
        budget: Number(section.dataset.budget), rank: selected, pattern_id: points[selected - 1][0]});
}

function pointerRank(event) {
    if (event.target.dataset.rank) return Number(event.target.dataset.rank);
    const position = event.clientX - svg.getBoundingClientRect().left;
    return clampRank(Math.round((position - left) * points.length / (right - left)));
}

const sizes = new ResizeObserver(draw);
function mount() {
    sizes.disconnect();
    section = element.querySelector(".dft-coverage");
    if (!section) return;
    svg = get(".dc-plot");
    points = JSON.parse(section.dataset.points);
    checkpoints = JSON.parse(section.dataset.checkpoints);
    selected = Number(section.dataset.selected);
    preview = selected;
    sizes.observe(svg);
    draw();
}
element.addEventListener("pointermove", event => {
    if (svg && event.target.closest(".dc-plot") && event.pointerType !== "touch") showRank(pointerRank(event));
});
element.addEventListener("pointerout", event => {
    if (svg && svg.contains(event.target) && !svg.contains(event.relatedTarget)) showRank(selected);
});
element.addEventListener("click", event => {
    if (!section) return;
    const button = event.target.closest("button[data-measure]");
    if (button) { measure = Number(button.dataset.measure); draw(); }
    else if (event.target.closest(".dc-checkpoint")) showRank(pointerRank(event));
    else if (event.target.closest(".dc-plot")) commit(pointerRank(event));
});
element.addEventListener("keydown", event => {
    if (!svg || event.target !== svg) return;
    const moves = {ArrowLeft: preview - 1, ArrowDown: preview - 1, ArrowRight: preview + 1,
        ArrowUp: preview + 1, Home: 1, End: points.length};
    if (event.key in moves) { event.preventDefault(); showRank(moves[event.key]); }
    else if (event.key === "Enter" || event.key === " ") { event.preventDefault(); commit(preview); }
});
element.addEventListener("dft-rank", event => {
    const {rank, patternId} = event.detail;
    if (section && points[rank - 1]?.[0] === patternId) {
        selected = rank;
        if (get(".dc-selected")) showRank(rank);
    }
});
watch("value", mount);
mount();
"""

# Move the existing chart marker to a pattern selected through a table without rebuilding its points.
SYNC_CHART_JS = """() => {
    const inspector = document.querySelector("#dft-pattern-inspector .dft-inspector");
    const chart = document.querySelector("#dft-coverage-chart .dft-coverage");
    if (chart && inspector) chart.dispatchEvent(new CustomEvent("dft-rank", {bubbles: true,
        detail: {rank: Number(inspector.dataset.rank), patternId: Number(inspector.dataset.patternId)}}));
}"""


# Several chart budgets and methods can reuse the same pool's eight published reference measurements.
@lru_cache(maxsize=len(POOL_SEEDS))
# Read the seed-zero baseline only at ranks where the experiment actually recorded it.
def _random_checkpoints(seed):
    # Build a compact sequence containing the pattern budget and both measured fault counts.
    checkpoints = []
    # Visit the recorded ranks in increasing order.
    for budget in BUDGETS:
        # Retrieve the timed seed-zero random ordering for the same pool.
        row = recorded_comparison(seed, budget).set_index("method").loc["random"]
        # Convert numeric table values to native integers for JSON transport.
        checkpoints.append((budget, int(row["total"]), int(row["rare"])))
    # Make the cached measurements immutable across visits.
    return tuple(checkpoints)


# Assemble a chart from the live simulator trace and the measured same-pool baseline.
def render_coverage_chart(selection, trace, rank):
    # Preserve all three run controls so a delayed point click can be checked against the current run.
    seed, method, budget = selection
    # Keep only the data required for plotting, hover feedback, and candidate identity.
    columns = ["pattern_id", "new_total", "new_rare", "cumulative_total", "cumulative_rare"]
    # Serialize numeric points compactly, retaining one entry for every verified rank.
    points = trace[columns].to_json(orient="values")
    # Show the random reference only for other methods, and only up to this chart's live budget.
    baseline = [row for row in _random_checkpoints(seed) if row[0] <= budget] if method != "random" else []
    # Give the recorded reference its own legend marker with a description of its sparse measurements.
    legend = '<span><i class="dc-diamond"></i>Recorded random order (seed 0)</span>' if baseline else ""
    # Keep chart graphics within their own keyboard stop and the two measure controls usable without a mouse.
    return f"""<section class="dft-coverage" aria-label="Verified cumulative coverage"
        data-seed="{int(seed)}" data-method="{escape(method, quote=True)}" data-budget="{int(budget)}"
        data-selected="{int(rank)}" data-points="{points}" data-checkpoints="{json.dumps(baseline, separators=(',', ':'))}">
        <div class="dc-heading"><h2>Cumulative coverage</h2>
            <div class="dc-toggle" role="group" aria-label="Faults to plot">
                <button type="button" data-measure="0" aria-pressed="true">All faults</button>
                <button type="button" data-measure="1" aria-pressed="false">Rare faults</button>
            </div></div>
        <div class="dc-legend"><span><i class="dc-sample"></i>Selected ordering</span>{legend}</div>
        <svg class="dc-plot" role="slider" tabindex="0" aria-label="Inspect coverage by pattern rank"
            aria-valuemin="1" aria-valuemax="{int(budget)}" aria-valuenow="{int(rank)}"></svg>
        <p class="dc-readout"></p>
        <p class="dc-help">Click a rank to inspect its pattern in the selected ordering. Use the arrow keys to explore and Enter to select.</p>
    </section>"""
