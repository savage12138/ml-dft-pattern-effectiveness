"""Check first-crossing counts and the pairing of prefix costs to frozen orders."""

import importlib
from pathlib import Path


# Exercise the reporting boundary with known labels and distinct synthetic clocks.
def test_pool_report_uses_each_frozen_order(monkeypatch, tmp_path):
    # Import the same script module that the production command invokes.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    # Defer importing script siblings until their directory is on the path.
    repeat = importlib.import_module("repeat_c432")
    # Use sixty candidates so the fifty-pattern reporting budget leaves a real tail.
    patterns = [tuple(map(int, f"{i:06b}")) for i in range(60)]
    # Reach 98% of fifty faults only after both candidates 0 and 59 appear.
    ids = repeat.original.identities(patterns)
    # Most candidates provide no detections and must still keep their original positions.
    labels = [row | {"detected_faults": []} for row in ids]
    # The first special candidate provides forty-eight of the fifty modeled faults.
    labels[0]["detected_faults"] = list(range(48))
    # The final special candidate adds exactly the forty-ninth required fault.
    labels[59]["detected_faults"] = [48]
    # Freeze each of the real thirty random permutations.
    shuffles = {str(s): repeat.original.random_order(60, s) for s in range(30)}
    # A hand-built learned order places the two useful candidates first.
    orders = {"random": shuffles["0"], "spe": [0, 59, *range(1, 59)]}
    # Supply exactly the input identities and order snapshots expected by the evaluator.
    repeat.original.save_json(tmp_path / "frozen.json", {"candidates": ids, "orders": orders, "random_orders": shuffles})
    # Give each method and repetition a distinct prefix-time curve.
    runs = []
    # Three deterministic cost traces let us check both raw readings and the median.
    for offset in (3, 1, 2):
        # Charge random one unit per candidate and SPE ten units per candidate.
        runs.append({name: {"online_seconds": [k * scale + offset for k in range(61)]}
                     # Give each synthetic method a recognizable time scale.
                     for name, scale in (("random", 1), ("spe", 10))})
    # Substitute known labels for the simulator in this small reporting regression.
    monkeypatch.setattr(repeat.original, "label_pool", lambda *args: labels)
    # Use deterministic measurements in place of elapsed wall-clock time.
    monkeypatch.setattr(repeat.original, "replay", lambda *args: runs)
    # Run actual bulk-file reading, coverage accumulation, first crossing and aggregation.
    result = repeat.measure_pool(tmp_path, None, patterns, {}, set(range(50)), {})
    # Compute the expected statistics from the positions of the two useful candidates.
    for seed, order in shuffles.items():
        # The first successful prefix ends at the later of the two positions.
        needed = max(order.index(0), order.index(59)) + 1
        # Directly count the two possible contributions at the fifty-candidate cutoff.
        count = 48 * (0 in order[:50]) + (59 in order[:50])
        # Check every shuffle separately, including seed zero.
        assert result["random_by_seed"][seed] == {"faults_at_50": count, "patterns_to_98": needed}
    # The timed random answer must come from its own seed-zero permutation.
    seed_zero = result["random_by_seed"]["0"]["patterns_to_98"]
    # Retrieve the paired random timings rather than an average of thirty orderings.
    random_hit = result["methods"]["random"]["at_98_percent"]
    # All three costs must be read at seed zero's exact first crossing.
    assert random_hit["seconds"] == [seed_zero + n for n in (3, 1, 2)]
    # SPE reaches forty-nine faults after exactly two candidates on its distinct clock.
    assert result["methods"]["spe"]["at_98_percent"]["median_seconds"] == 22
    # Nonattainment is explicit, even when the final prefix plateaus.
    assert repeat.first_hit([0, 47, 48, 48], 49) is None
