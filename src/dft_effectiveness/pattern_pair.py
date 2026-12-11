"""Compare the applied inputs and the complete fault sets of two c1908 patterns."""

from functools import lru_cache
from html import escape

from dft_effectiveness import detect_faults
from dft_effectiveness.demo import _check_seed, _circuit, _patterns

# Use the same theme colors as the inspector while keeping all comparison styles local.
PAIR_CSS = """
.dft-pair {
    --ink: var(--body-text-color, #172c2a);
    --muted: var(--body-text-color-subdued, #536763);
    --line: var(--border-color-primary, #cfdbd8);
    --surface: var(--block-background-fill, #fff);
    --inset: var(--background-fill-secondary, #f3f7f5);
    --first: #168176;
    --second: #6479b8;
    --shared: repeating-linear-gradient(135deg, #476c81 0 4px, #699399 4px 7px);
    color: var(--ink); background: var(--surface); border: 1px solid var(--line);
    border-radius: 14px; overflow: hidden; font-family: Inter, system-ui, sans-serif;
    font-variant-numeric: tabular-nums; container-type: inline-size;
}
.dft-pair * { box-sizing: border-box; }
.dft-pair h3, .dft-pair p, .dft-pair dl, .dft-pair dd, .dft-pair ol { margin: 0; }
.dft-pair section { padding: 16px 18px; }
.dft-pair section + section { border-top: 1px solid var(--line); }
.dft-pair h3 { color: var(--ink); font-size: 17px; font-weight: 650; line-height: 1.35; }
.dft-pair p { color: var(--muted); font-size: 13px; line-height: 1.45; }
.dft-pair .pp-heading { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 4px 16px; }
.dft-pair strong { color: var(--ink); font-weight: 650; }
.dft-pair .pp-bar { display: flex; height: 13px; margin: 12px 0; border-radius: 5px; overflow: hidden; background: var(--inset); }
.dft-pair .pp-first { background: var(--first); }
.dft-pair .pp-both { background: var(--shared); }
.dft-pair .pp-second { background: var(--second); }
.dft-pair dl { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.dft-pair dt { color: var(--muted); font-size: 13px; line-height: 1.3; }
.dft-pair dt::before { content: ""; display: inline-block; width: .68em; height: .68em; margin-right: 5px; border-radius: 2px; }
.dft-pair .pp-key-first::before { background: var(--first); }
.dft-pair .pp-key-both::before { background: var(--shared); }
.dft-pair .pp-key-second::before { background: var(--second); }
.dft-pair dd { color: var(--ink); font-size: 22px; font-weight: 650; line-height: 1.4; }
.dft-pair .pp-pins { display: grid; grid-template-columns: repeat(11, minmax(0, 1fr)); gap: 4px; list-style: none; padding: 0; margin-top: 10px; }
.dft-pair .pp-pin { display: grid; text-align: center; justify-items: center; padding: 3px 0;
    border: 1px solid var(--line); border-radius: 4px; line-height: 1.15; color: var(--muted);
    background: var(--inset); font-family: ui-monospace, monospace; }
.dft-pair .pp-pin small { font-size: 11px; color: inherit; }
.dft-pair .pp-values { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; font-size: 14px; }
.dft-pair .pp-diff { background: #21514b; color: #fff; border-color: #26766b; }
.dft-pair .pp-diff b { text-decoration: underline; text-underline-offset: 2px; }
@container (max-width: 525px) {
    .dft-pair .pp-pins { grid-template-columns: repeat(7, minmax(0, 1fr)); }
    .dft-pair section { padding: 12px; }
}
"""


# Simulate at most the two vectors the visitor explicitly compares, independently of rank.
@lru_cache(maxsize=32)
# Keep a bounded set of recent complete detections for repeated comparisons.
def _detections(bits):
    # Convert the full vector to an ordered tuple without losing any leading zero.
    return detect_faults(_circuit(), tuple(map(int, bits)))


# Confirm the displayed input belongs to this exact candidate before joining its detections.
def _checked_bits(seed, row):
    # Recover the original candidate identifier stored in either the ranking or the live trace.
    candidate = int(row["pattern_id"])
    # Use the pool generator and input order used by the ranking itself.
    patterns = _patterns(seed)
    # Check the bounds explicitly because negative Python indices would select another candidate.
    if not 0 <= candidate < len(patterns):
        # Prevent an invalid ID from being paired with valid circuit measurements.
        raise ValueError("The selected candidate is outside this pool.")
    # Retrieve the exact input string from the selected row.
    bits = row["inputs"]
    # Compare its fixed-width representation to the pool before using the comparison cache.
    if bits != "".join(map(str, patterns[candidate])):
        # A stale selection from a different pool can have the same numerical ID.
        raise ValueError("The candidate input vector differs from its pool entry.")
    # Return the checked binary string for rendering and optional measurement.
    return bits


# Render one tile with both bits under the pin name from the original netlist.
def _pin_tile(pin, first, second, first_id, second_id):
    # Preserve the source label safely when placing it in visible text and accessible labels.
    name = escape(pin)
    # Apply a contrasting background and an underline to pins driven differently.
    style = "pp-pin pp-diff" if first != second else "pp-pin"
    # Include the two candidate IDs in each accessible label so it stands alone.
    return f"""<li class="{style}" aria-label="Pin {name}, pattern {first_id} drives {first}, pattern {second_id} drives {second}">
        <small>{name}</small><span class="pp-values"><b>{first}</b><b>{second}</b></span></li>"""


# Partition the complete detector sets into exclusive and shared fault identities.
def _fault_overlap(first_bits, second_bits, first_id, second_id):
    # Each detector returns every observed fault separately from the cumulative trace.
    first, second = _detections(first_bits), _detections(second_bits)
    # Count only identical circuit site and stuck-at-value pairs as shared.
    shared = len(first & second)
    # Removing shared identities leaves the two exclusive groups.
    first_only, second_only = len(first) - shared, len(second) - shared
    # The three disjoint groups sum to the number of distinct faults found by this pair.
    union = first_only + shared + second_only
    # A zero-fault pair has no colored segments.
    scale = max(union, 1)
    # Size the three segments proportionally and include every count independently as text.
    return f"""<section><div class="pp-heading"><h3>Fault overlap</h3>
        <p><strong>{union:,}</strong> distinct faults detected by this pair</p></div>
        <div class="pp-bar" aria-hidden="true"><span class="pp-first" style="width:{100 * first_only / scale:.4f}%"></span>
        <span class="pp-both" style="width:{100 * shared / scale:.4f}%"></span>
        <span class="pp-second" style="width:{100 * second_only / scale:.4f}%"></span></div>
        <dl><div><dt class="pp-key-first">Only {first_id}</dt><dd>{first_only:,}</dd></div>
        <div><dt class="pp-key-both">Both patterns</dt><dd>{shared:,}</dd></div>
        <div><dt class="pp-key-second">Only {second_id}</dt><dd>{second_only:,}</dd></div></dl></section>"""


# Compare either two blind ranking rows or two candidates from a matching verified run.
def render_pattern_pair(seed, row_a, row_b, *, verified: bool):
    # Explain the next available action for a one-pattern budget or duplicate selection.
    if row_a is None or row_b is None or row_a["pattern_id"] == row_b["pattern_id"]:
        # With fewer than two distinct candidates there is no useful exclusive-coverage comparison.
        return '<article class="dft-pair"><section><p>Choose two different patterns to compare. A pattern budget of at least two makes a pair available.</p></section></article>'
    # Only admit seeds from this frozen study before accessing the generated pools.
    _check_seed(seed)
    # Validate both candidate identities even when no fault measurements are requested.
    first_bits, second_bits = _checked_bits(seed, row_a), _checked_bits(seed, row_b)
    # Use numerical IDs in all visible and accessible labels.
    first_id, second_id = int(row_a["pattern_id"]), int(row_b["pattern_id"])
    # Show measurements only when this visitor has already simulated the matching selection.
    overlap = _fault_overlap(first_bits, second_bits, first_id, second_id) if verified else '<section><h3>Fault overlap</h3><p>Simulate the selected patterns to measure fault overlap.</p></section>'
    # Keep the vector comparison in circuit order for both candidates.
    pins = _circuit().inputs
    # Each differing pair of bits contributes exactly one to the input Hamming distance.
    different = sum(a != b for a, b in zip(first_bits, second_bits, strict=True))
    # Pair each original pin label with the exact applied bit for each selected pattern.
    tiles = "".join(_pin_tile(pin, a, b, first_id, second_id) for pin, a, b in zip(pins, first_bits, second_bits, strict=True))
    # Present the digit pairs side by side with cues that also work without color.
    return f"""<article class="dft-pair" aria-label="Two-pattern comparison">{overlap}
        <section><div class="pp-heading"><h3>Input comparison</h3><p><strong>{different} of {len(pins)} pins differ</strong></p></div>
        <p>Each pin shows pattern <strong>{first_id}</strong> on the left and <strong>{second_id}</strong> on the right.
        Underlined bits differ.</p><ol class="pp-pins" aria-label="Input pin comparisons in circuit order">{tiles}</ol></section></article>"""
