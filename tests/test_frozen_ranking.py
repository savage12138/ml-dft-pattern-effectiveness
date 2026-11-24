"""Check feature parity, label permuting, family weighting and the real released pipelines."""

import importlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dft_effectiveness import read_bench
from dft_effectiveness.frozen_ranking import columns, feature_matrix, frozen_order, load_frozen
from dft_effectiveness.ranking import generate_patterns

# Locate only development fixtures and the published model artifacts.
ROOT = Path(__file__).resolve().parents[1]
# Use the actual bundle for regression coverage of the user's normal scoring entry point.
BUNDLE = ROOT / "results/c1908_freeze_v1"


# Import the same diagnostic functions used by the executable main.
@pytest.fixture
# Restrict the sibling-script search path change to this test.
def driver(monkeypatch):
    # Use this checkout's scripts without copying scientific logic into the tests.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    # Importing the script never starts training or opens a benchmark.
    return importlib.import_module("freeze_development_models")


# Show that the input-only representation needs no topology or healthy simulator.
def test_input_only_binary_fraction():
    # Give the extractor just the input width, with no gate or labeling interface.
    circuit = SimpleNamespace(inputs=["a", "b", "c"])
    # Cover the extremes and an intermediate fraction.
    bits = [(0, 0, 0), (1, 1, 0), (1, 1, 1)]
    # The standalone inexpensive path must produce a single numeric column per row.
    np.testing.assert_array_equal(feature_matrix("input", circuit, bits), [[0], [2 / 3], [1]])
    # Reject nonbinary data before it becomes a model score.
    with pytest.raises(ValueError, match="binary"):
        # A malformed value could otherwise silently appear to be a legitimate input mean.
        feature_matrix("input", circuit, [(2, 0, 0)])
    # Enforce the declared input width even for a purely input-based model.
    with pytest.raises(ValueError, match="binary"):
        # The circuit requires three bits in every vector.
        feature_matrix("input", circuit, [(0, 0)])


# Check that a shuffle moves whole paired targets inside each training circuit only.
def test_shuffle_alignment_and_isolation(driver):
    # Use unequal row counts and circuit-specific fault names to detect inter-circuit mixing.
    pools = {}
    # Create two distinct synthetic populations with multiple positive and negative rows.
    for name, n in (("a", 16), ("b", 21)):
        # Distinct detection counts identify each original training row exactly.
        sets = [{f"{name}{j}" for j in range(i)} for i in range(n)]
        # Positive indicators are deterministic functions of original row identities.
        hits = [{"rare"} if i % 3 == 0 else set() for i in range(n)]
        # Keep the row numbers as unmistakable fixed feature values.
        pools[name] = driver.Pool({"input": np.arange(n)[:, None]}, sets, hits, n, 1)
    # Apply one reproducible seed to the same two supported targets.
    reg, binary = driver.training_views(pools, "input", 157011)
    # Check target identity, support, locality and fixed feature order for each circuit.
    for name, pool in pools.items():
        # Counts uniquely identify the permuted source rows in this fixture.
        indices = reg[name].counts.tolist()
        # Ensure all rows remain represented once and that a genuine shuffle occurred.
        assert sorted(indices) == list(range(len(indices))) and indices != sorted(indices)
        # Binary labels must follow those same rows, without changing their class balance.
        assert binary[name][1].tolist() == [bool(pool.hits[i]) for i in indices]
        # Full detection sets must still belong to the same fault namespace.
        assert reg[name].detections == [pool.detected[i] for i in indices]
        # Input rows must remain in their original order in both training representations.
        assert binary[name][0] is reg[name].matrix is pool.matrices["input"]
    # A circuit identity contributes to the seed even when two circuits have equal size.
    assert driver.label_order(20, 157011, "a") != driver.label_order(20, 157011, "b")
    # The true-label condition leaves every row in place.
    assert driver.label_order(12, None, "a") == list(range(12))


# Guard against double weighting the related implementations or selecting a shuffled arm.
def test_equal_family_vote_and_exact_tie(driver):
    # Give the paired family a combined weight of exactly one third.
    families = [["a"], ["b"], ["c", "d"]]
    # Make full win by circuit averaging but input win by the declared family average.
    full = {"a": 0, "b": 0, "c": 1, "d": 1}
    # Record only the endpoints needed for selection plus a misleading shuffle control.
    outcomes = {}
    # Preserve separate values for rare and full-universe coverage.
    for n, value in full.items():
        # Use a constant baseline of 0.4 for the input-only model.
        outcomes[n] = {}
        # Give logistic identical rare coverage on both modes to test the exact-tie rule.
        for mode, area in (("input", 0.4), ("full", value)):
            # True coverage determines the choice even with a strong-looking shuffled score.
            row = {"true": {"total_area": area, "rare_area": 0.5}, "157011": {"total_area": 1, "rare_area": 1}}
            # Use the same constructed metric set for the three model families.
            outcomes[n][mode] = dict.fromkeys(("ridge", "tree", "rare_logistic"), row)
    # Each singleton has one vote and the pair shares the remaining vote.
    assert driver.family_mean(full, families) == pytest.approx(1 / 3)
    # Select independently for each objective with the input-only exact-tie rule.
    assert all(c["mode"] == "input" for c in driver.choose_modes(outcomes, families, ["input", "full"]).values())


# Compare the actual deployment entry point with direct sklearn predictions and stable ordering.
@pytest.mark.parametrize("method", ["ridge", "tree", "rare_logistic"])
# Score only an already validated development netlist using fresh diagnostic inputs.
def test_frozen_ranking_matches_direct_predictions(method):
    # Use the c432 development fixture so this test can run while the final benchmark is sealed.
    circuit = read_bench(ROOT / "data/raw/c432.bench")
    # Include a duplicate to exercise exact score ties at inference.
    bits = generate_patterns(len(circuit.inputs), 24, 4637)
    # Add the first candidate again as a distinct retained pool position.
    bits.append(bits[0])
    # Recover the real production estimator and its recorded feature schema.
    model, mode, seed = load_frozen(BUNDLE, method)
    # Independently extract the complete schema and select just the required columns.
    x = feature_matrix("full", circuit, bits)[:, [columns("full").index(c) for c in columns(mode)]]
    # Obtain the raw regression score or the classifier's positive probability.
    y = model.predict_proba(x)[:, 1] if method == "rare_logistic" else model.predict(x)
    # Create an independent priority list and retain both copies of the repeated candidate.
    priority = list(range(len(y)))
    # Use the published seed without accessing any fault-simulation labels.
    random.Random(seed).shuffle(priority)
    # Check deployment feature extraction, scoring, tie resolution and full-permutation shape.
    assert frozen_order(BUNDLE, method, circuit, bits) == sorted(priority, key=lambda i: -y[i])


# A corrupt fitted artifact must never silently enter a final-scoring run.
def test_reject_changed_frozen_artifact(tmp_path):
    # Read the real release metadata, preserving the expected fitted-model digest.
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    # Place the test copy and an intentionally corrupt model in a private temporary folder.
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    # Avoid invoking deserialization at all when expected bytes have changed.
    (tmp_path / manifest["models"]["ridge"]["file"]).write_bytes(b"changed")
    # The production loader should stop before attempting to interpret these bytes.
    with pytest.raises(ValueError, match="mismatch"):
        # Check the same entry point the held-out evaluation will use.
        load_frozen(tmp_path, "ridge")


# Bind the exact future design to the fitted bundle without opening final-circuit data.
def test_five_pool_protocol_matches_frozen_artifacts(driver):
    # Read only the versioned experiment specification and the artifact manifest.
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    # Resolve the same public configuration that the eventual evaluator will use.
    path = ROOT / manifest["protocol"]
    # Catch changes to any chosen seed, denominator, cutoff or timing rule after the freeze.
    assert driver.ranking.file_hash(path) == manifest["source_sha256"][manifest["protocol"]]
    # Check the user-requested design directly as well as its recorded bytes.
    protocol = json.loads(path.read_text())
    # Preserve equal-probability, fixed-size pools on one reserved circuit.
    generation = protocol["candidate_generator"]
    # The five test seeds, independent rarity seed and independent validation seed are all distinct.
    distinct_seeds = {*generation["seeds"], protocol["reference"]["seed"], protocol["validation"]["seed"]}
    # The two independent evaluator seeds must add two new values to the five candidate seeds.
    assert len(generation["seeds"]) == 5 and len(distinct_seeds) == 7
    # Test the planned population size and input distribution without materializing any final vectors.
    assert (protocol["final_circuit"], generation["patterns_per_pool"], generation["probability_one"]) == ("c1908", 1000, 0.5)
    # Only the four development circuits contributed to the final fit.
    assert manifest["training_rows"] == dict.fromkeys(("c432", "c880", "c499", "c1355"), 2000)
    # Confirm that the primary rarity definition remains the original independent-reference rule.
    assert protocol["reference"]["size"] == 4096 and protocol["reference"]["primary_observations"] == [1, 20]
