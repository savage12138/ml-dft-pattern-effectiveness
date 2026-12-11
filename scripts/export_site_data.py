"""Rebuild the static c1908 explorer from the Gradio rankings and verified simulator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from run_c1908 import observe
from run_ranking_experiment import digest

from dft_effectiveness import fault_universe, simulate
from dft_effectiveness.demo import (
    BUDGETS,
    METHODS,
    POOL_SEEDS,
    ROOT,
    _circuit,
    _patterns,
    _rare_faults,
    rank_patterns,
    recorded_comparison,
    recorded_summary,
)

# Keep the served files alongside the explorer so reviewing the site needs only a web server.
DESTINATION = ROOT / "sites/c1908-pattern-explorer/dist/data"
# Display the same names as the Gradio controls, starting with its default classifier.
METHOD_NAMES = {
    # List the three learned models in interface order.
    "rare_logistic": "Rare-fault classifier", "ridge": "Ridge regression", "tree": "Shallow tree",
    # Both baselines order the same pool without assigning a numerical model score.
    "diversity": "Input diversity", "random": "Random (seed 0)",
# Finish the selector labels.
}


# Produce compact standard JSON and reject invalid floating-point values before writing a file.
def write_json(path, value):
    # Preserve exact input strings and full precision while omitting whitespace between values.
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


# Preserve every blind order before accessing detection data or the independent rarity map.
def pool_orders(seed):
    # Retain original candidate IDs, ordering and unrounded scores for the CSV download.
    orders = {}
    # Reuse the demo's public entry point for all five ranking methods.
    for method in METHODS:
        # Rank the entire pool so the browser can explore every supported budget locally.
        table = rank_patterns(seed, method, len(_patterns(seed)))
        # Each two-element array contains the original candidate ID and its score, if applicable.
        orders[method] = [(row.pattern_id, row.score) for row in table.itertuples()]
    # Leave numerical scores absent for random ordering and input diversity, just as in Gradio.
    return orders


# Check the computed fault sets against both the original labels and each published checkpoint.
def verify_pool(seed, masks, rare, orders):
    # Hash the complete detection sets in the same order and encoding as the published experiment.
    fingerprint = digest([format(mask, "x") for mask in masks])
    # Refuse any per-pattern disagreement, including changes hidden by identical final counts.
    if fingerprint != recorded_summary()["pools"][str(seed)]["labels_sha256"]:
        # Identify the population that needs investigation before releasing the data.
        raise ValueError(f"Per-pattern fault sets disagree with the published digest for {seed}")
    # Look up the original integer observations separately from the newly computed bit sets.
    checkpoints = {b: recorded_comparison(seed, b).set_index("method") for b in BUDGETS}
    # Verify each learned order and baseline against all eight recorded budgets.
    for method, order in orders.items():
        # Start a fresh union so earlier rankings cannot contribute detections to this one.
        seen = 0
        # Count discoveries in the same one-based rank sequence shown by the browser.
        for rank, (pattern_id, _) in enumerate(order, start=1):
            # Include each distinct fault once, regardless of how many patterns detect it.
            seen |= masks[pattern_id]
            # Only the eight recorded budgets have a published measurement to compare.
            if rank in checkpoints:
                # Obtain this exact pool and method's distinct total and rare counts.
                expected = checkpoints[rank].loc[method, ["total", "rare"]].tolist()
                # Intersect the accumulated set with the independently defined rare faults.
                if [seen.bit_count(), (seen & rare).bit_count()] != expected:
                    # Stop export on any discrepant checkpoint instead of presenting it as verified.
                    raise ValueError(f"Published coverage mismatch for {seed}/{method} at rank {rank}")
    # Supply seed-zero random checkpoints as integer counts for the chart's reference markers.
    return [[b, int(t.at["random", "total"]), int(t.at["random", "rare"])] for b, t in checkpoints.items()]


# Regenerate a single copy of each candidate's healthy signal counts and complete fault set.
def export_pool(folder, seed, orders, positions, rare, width):
    # Use the checksum-validated benchmark and original candidate identities from Gradio.
    circuit = _circuit()
    # Regenerate the same immutable binary patterns in their original ID order.
    candidates = _patterns(seed)
    # Run the project's complete deductive detector once per candidate without fault dropping.
    masks = observe(circuit, candidates, positions)
    # Accept these results only if they reproduce the published sets and ranked coverage.
    baseline = verify_pool(seed, masks, rare, orders)
    # Save the three compact inspector inputs, keeping large per-gate logic traces out of the site.
    patterns = []
    # Preserve generator order so each array index remains the public pattern ID.
    for bits in candidates:
        # Evaluate the same healthy Boolean circuit as the Gradio feature extractor.
        healthy = simulate(circuit, bits)
        # Count the gates whose driving signal is high under this candidate.
        gate_high = sum(healthy[gate.output] for gate in circuit.gates)
        # Count externally observable high primary-output pins separately.
        output_high = sum(healthy[pin] for pin in circuit.outputs)
        # Keep input bits as text so leading zeros and declaration order survive JSON and CSV.
        patterns.append(("".join(map(str, bits)), gate_high, output_high))
    # Store each pattern's detections as consecutive bytes, least-significant bit first.
    (folder / f"{seed}.bin").write_bytes(b"".join(mask.to_bytes(width, "little") for mask in masks))
    # Share this metadata across all methods and budgets in the current pool.
    write_json(folder / f"{seed}.json", {"patterns": patterns, "orders": orders, "randomCheckpoints": baseline})


# Build every asset in a temporary directory and publish the files locally after all checks pass.
def main():
    # Compute every complete blind ranking before the first call to the evaluator.
    orders_by_pool = {seed: pool_orders(seed) for seed in POOL_SEEDS}
    # The validated benchmark fixes both primary-pin order and the complete modeled fault universe.
    circuit = _circuit()
    # Bind every bit position to the lexicographically sorted ID used in the original study.
    ids = sorted(fault.id for fault in fault_universe(circuit))
    # Reuse this map for every pool and for the shared independent rarity mask.
    positions = {fault_id: index for index, fault_id in enumerate(ids)}
    # Round up so the bit layout would also work for a universe not divisible by eight.
    width = (len(ids) + 7) // 8
    # Build the independent reference subset using the original inclusive 1–20 observation rule.
    rare = sum(1 << positions[fault.id] for fault in _rare_faults())
    # Give the browser the shared dimensions, input names and supported selection options.
    manifest = {
        # These protocol choices and human-readable names define the explorer selectors.
        "seeds": POOL_SEEDS, "budgets": BUDGETS, "methods": METHOD_NAMES,
        # These topology fields give exact denominators to the healthy-signal inspector.
        "pins": circuit.inputs, "gateCount": len(circuit.gates), "outputCount": len(circuit.outputs),
        # The browser uses this byte width to slice each pattern's independently verified set.
        "faultCount": len(ids), "rareCount": rare.bit_count(), "bytesPerPattern": width,
    # Finish the shared data manifest.
    }
    # Prepare the parent folder before placing the temporary sibling on the same filesystem.
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    # A failed verification leaves the previously exported files intact.
    with TemporaryDirectory(dir=DESTINATION.parent) as temporary:
        # Address the generated files using paths relative to this particular export.
        folder = Path(temporary)
        # Let the browser identify rare faults through the same bit assignment as per-pattern sets.
        (folder / "rare.bin").write_bytes(rare.to_bytes(width, "little"))
        # Export one small JSON file and one packed detection file per user-selectable pool.
        for seed, orders in orders_by_pool.items():
            # Each pool must match both its complete detection digest and all 40 published checkpoints.
            export_pool(folder, seed, orders, positions, rare, width)
        # Publish the shared bit layout and supported controls with the verified observations.
        write_json(folder / "manifest.json", manifest)
        # Make the serving directory on the first run only.
        DESTINATION.mkdir(exist_ok=True)
        # Replace complete files without exposing a partially written JSON or detection file.
        for path in folder.iterdir():
            # Keep the original file name as the stable relative URL used by the browser.
            path.replace(DESTINATION / path.name)
    # Report the verified pool and checkpoint counts for people running the script locally.
    print(f"Exported {len(POOL_SEEDS)} verified pools and {len(POOL_SEEDS) * len(METHODS) * len(BUDGETS)} checkpoints to {DESTINATION}")


# Allow direct execution without starting an export when the module is imported.
if __name__ == "__main__":
    # Rebuild and check all deployable c1908 data using the current checkout.
    main()
