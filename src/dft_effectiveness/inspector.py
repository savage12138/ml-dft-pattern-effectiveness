"""Show a c1908 candidate's input vector, healthy logic and measured fault contribution."""

from html import escape

from dft_effectiveness.demo import _POOL_SIZE, _circuit, pattern_features

# Mark the active candidate in the sorted or scrolled Gradio ranking whenever the inspector changes.
RANK_HIGHLIGHT_JS = """
const ranking = document.getElementById("dft-ranks");
if (ranking) {
    let pending = 0;
    function highlight() {
        pending = 0;
        const current = element.querySelector(".dft-inspector");
        if (!current) return;
        for (const row of ranking.querySelectorAll('[role="row"][data-index]')) {
            const rank = row.querySelector('[aria-colindex="1"]')?.textContent.trim();
            const id = row.querySelector('[aria-colindex="2"]')?.textContent.trim();
            if (rank === current.dataset.rank && id === current.dataset.patternId) {
                row.setAttribute("aria-current", "true");
            } else {
                row.removeAttribute("aria-current");
            }
        }
    }
    function refresh() {
        if (!pending) pending = requestAnimationFrame(highlight);
    }
    const changes = new MutationObserver(refresh);
    changes.observe(ranking, {childList: true, characterData: true, subtree: true});
    watch("value", refresh);
    refresh();
}
"""

# Style only the inspector so the same panel can appear beside either interactive table.
INSPECTOR_CSS = """
.dft-inspector {
    --ink: var(--body-text-color, #172c2a);
    --muted: var(--body-text-color-subdued, #536763);
    --line: var(--border-color-primary, #cfdbd8);
    --surface: var(--block-background-fill, #fff);
    --inset: var(--background-fill-secondary, #f3f7f5);
    --teal: var(--color-accent, #0f766e);
    color: var(--ink); background: var(--surface); border: 1px solid var(--line);
    border-radius: 14px; overflow: hidden; font-family: Inter, system-ui, sans-serif;
    font-variant-numeric: tabular-nums; container-type: inline-size;
}
.dft-inspector * { box-sizing: border-box; }
.dft-inspector h2, .dft-inspector h3, .dft-inspector h4, .dft-inspector p,
.dft-inspector ol, .dft-inspector dl, .dft-inspector dt, .dft-inspector dd { margin: 0; }
.dft-inspector .pi-header {
    background: #123d39; color: #fff; padding: 16px 18px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.dft-inspector .pi-header h2 {
    font-size: 23px; line-height: 1.15; color: inherit; font-weight: 650; letter-spacing: -.025em;
}
.dft-inspector .pi-label {
    display: block; color: #bce3da; font-weight: 650; font-size: 11px;
    text-transform: uppercase; letter-spacing: .1em; margin-bottom: 4px;
}
.dft-inspector .pi-rank {
    font-size: 13px; background: #21514b; padding: 4px 9px; border-radius: 6px; color: #ecfffa;
}
.dft-inspector .pi-section { padding: 14px 18px; }
.dft-inspector .pi-section + .pi-section { border-top: 1px solid var(--line); }
.dft-inspector h3 { color: var(--ink); font-size: 16px; font-weight: 650; line-height: 1.35; }
.dft-inspector .pi-caption { color: var(--muted); font-size: 13px; line-height: 1.45; }
.dft-inspector .pi-bits {
    display: grid; grid-template-columns: repeat(11, minmax(0, 1fr)); gap: 4px;
    list-style: none; padding: 0; margin: 9px 0 0;
}
.dft-inspector .pi-bit {
    display: flex; justify-content: center; align-items: center; flex-direction: column;
    border: 1px solid var(--line); background: var(--inset); color: var(--ink);
    border-radius: 4px; padding: 3px 0; font-family: ui-monospace, monospace; line-height: 1.1;
}
.dft-inspector .pi-bit-1 { background: #17695f; color: #fff; border-color: #17695f; }
.dft-inspector .pi-bit b { font-size: 14px; }
.dft-inspector .pi-bit small { font-size: 10px; margin-top: 1px; color: inherit; }
.dft-inspector .pi-signals, .dft-inspector .pi-metrics {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 9px;
}
.dft-inspector .pi-stage h4, .dft-inspector .pi-metrics dt {
    font-size: 13px; font-weight: 650; color: var(--ink); line-height: 1.25;
}
.dft-inspector .pi-count { margin-top: 5px; color: var(--muted); font-size: 13px; }
.dft-inspector .pi-count strong, .dft-inspector .pi-metrics dd {
    font-size: 22px; font-weight: 650; line-height: 1.25; letter-spacing: -.025em; color: var(--ink);
}
.dft-inspector .pi-meter { height: 4px; margin: 5px 0; border-radius: 2px; background: var(--line); }
.dft-inspector .pi-meter span { display: block; background: var(--teal); height: 100%; border-radius: inherit; }
.dft-inspector .pi-share { font-size: 12px; font-weight: 600; color: var(--ink); }
.dft-inspector .pi-stage .pi-caption { margin-top: 3px; }
.dft-inspector .pi-metrics dd { margin-top: 3px; }
.dft-inspector .pi-metrics div { padding-left: 8px; border-left: 3px solid var(--line); }
.dft-inspector .pi-metrics .pi-new { border-color: #19867b; }
.dft-inspector .pi-metrics .pi-rare { border-color: #c16a39; }
.dft-inspector .pi-foot { margin-top: 10px; }
.dft-inspector .pi-back { display: none; }
@media (max-width: 760px) {
    .dft-inspector .pi-back { display: block; padding: 0 18px 14px; color: var(--link-text-color, var(--ink)); font-size: 13px; }
}
@container (max-width: 375px) {
    .dft-inspector .pi-section, .dft-inspector .pi-header { padding: 12px; }
    .dft-inspector .pi-signals { grid-template-columns: 1fr; gap: 8px; }
    .dft-inspector .pi-stage { display: grid; grid-template-columns: 1fr auto; align-items: baseline; column-gap: 7px; }
    .dft-inspector .pi-stage .pi-meter { margin: 3px 0; }
    .dft-inspector .pi-stage .pi-caption { grid-column: 1 / -1; }
    .dft-inspector .pi-count { margin: 0; }
    .dft-inspector .pi-bits { gap: 2px; }
}
"""


# Display one stage of fault-free logic with its own physical denominator.
def _signal_stage(label, fraction, total, description):
    # Recover the integer count from the healthy feature and the exact group size.
    active = round(fraction * total)
    # Show a percentage to one decimal place and use it as the meter's width.
    share = f"{fraction:.1%}"
    # Keep the group name, absolute count, percentage and definition visible together.
    return f"""<div class="pi-stage">
        <h4>{label}</h4><p class="pi-count"><strong>{active:,}</strong> of {total:,}</p>
        <div class="pi-meter" aria-hidden="true"><span style="width:{share}"></span></div>
        <div class="pi-share">{share}</div><p class="pi-caption">{description}</p>
    </div>"""


# Explain a verified pattern's contribution relative to the patterns ranked ahead of it.
def _contribution_section(row):
    # Use a prompt before simulation so future detections never appear as predictions.
    if row is None:
        # Give the visitor a direct way to reveal this candidate's verified effect.
        return '<section class="pi-section"><h3>Fault contribution</h3><p class="pi-caption">Simulate the selected patterns to see which faults this pattern adds.</p></section>'
    # Read the actual per-pattern detector count from this selection's trace.
    detected = int(row["detected"])
    # A fault is new only the first time it occurs in this particular order.
    new = int(row["new_total"])
    # The new rare count is a subset of the new total.
    rare = int(row["new_rare"])
    # Quote the trace's cumulative counts through this particular row.
    total_so_far, rare_so_far = int(row["cumulative_total"]), int(row["cumulative_rare"])
    # Use separate measurement labels and explain the overlap between patterns.
    return f"""<section class="pi-section">
        <h3>Fault contribution</h3>
        <dl class="pi-metrics">
            <div><dt>Detected here</dt><dd>{detected:,}</dd></div>
            <div class="pi-new"><dt>New at this rank</dt><dd>{new:,}</dd></div>
            <div class="pi-rare"><dt>New rare faults</dt><dd>{rare:,}</dd></div>
        </dl>
        <p class="pi-caption pi-foot">Earlier patterns already detected {detected - new:,} of this pattern’s faults.
        The new rare faults are included in the new total.</p>
        <p class="pi-caption">Through this rank, the selection has detected <strong>{total_so_far:,}</strong>
        distinct faults, including <strong>{rare_so_far:,}</strong> rare.</p>
    </section>"""


# Render the same inspector from the ranked candidates or from any verified trace row.
def render_inspector(rank, pattern_id, bits, contribution=None):
    # Validate the binary string and evaluate the healthy circuit through the existing extractor.
    values = pattern_features(bits)
    # Read pin names in the original BENCH input declaration order.
    pins = _circuit().inputs
    # Label every digit with its physical pin name, retaining all leading zeros.
    tiles = "".join(
        # Include the meaning in the accessible name as well as the visible value and pin label.
        f'<li class="pi-bit pi-bit-{bit}" aria-label="Input pin {escape(pin)}, logic {bit}"><b>{bit}</b><small>{escape(pin)}</small></li>'
        # Pair labels with validated binary digits and reject any unexpected width mismatch.
        for pin, bit in zip(pins, bits, strict=True)
    # Finish the ordered strip of binary tiles.
    )
    # Use the applied input fraction and actual number of input pins.
    inputs = _signal_stage("Inputs at 1", values["input_one_fraction"], len(pins), "Input pins this pattern drives high.")
    # Show how the healthy input vector propagates through the gates.
    gates = _signal_stage("Gate outputs at 1", values["gate_output_one_fraction"], int(values["gate_count"]), "Logic gates producing a 1 inside the circuit.")
    # Distinguish internal gate values from externally observable output pins.
    outputs = _signal_stage("Primary outputs at 1", values["output_one_fraction"], int(values["output_count"]), "Output pins where a 1 is observable outside the circuit.")
    # Put verified contributions first when inspecting a completed run.
    contribution_html = _contribution_section(contribution)
    # Place the pre-simulation prompt below the available healthy measurements.
    before_signals, after_signals = (contribution_html, "") if contribution is not None else ("", contribution_html)
    # Use integer identity fields so selected table data cannot introduce markup.
    return f"""<article class="dft-inspector" aria-label="Pattern inspector" data-rank="{int(rank)}" data-pattern-id="{int(pattern_id)}">
        <header class="pi-header"><div><span class="pi-label">Pattern inspector</span>
        <h2>Pattern {int(pattern_id)}</h2></div><span class="pi-rank">Rank {int(rank):,} of {_POOL_SIZE:,}</span></header>
        {before_signals}
        <section class="pi-section"><h3>Input vector</h3>
        <p class="pi-caption">Each tile shows the applied bit above its input pin name, in circuit order.</p>
        <ol class="pi-bits" aria-label="Input bits in primary-input order">{tiles}</ol></section>
        <section class="pi-section"><h3>Fault-free signals</h3>
        <div class="pi-signals">{inputs}{gates}{outputs}</div></section>
        {after_signals}
        <a class="pi-back" href="#dft-ranks">Back to ranked candidates</a>
    </article>"""
