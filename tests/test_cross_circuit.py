"""Check the nested family boundaries, equal family weighting, and reference evidence."""

import importlib
from pathlib import Path

import numpy as np
import pytest

# Resolve imports exactly as the standalone scientific driver does.
ROOT = Path(__file__).resolve().parents[1]


# Let the script find its sibling validators during a test run.
@pytest.fixture
# Importing the driver must not execute any simulation or fitting.
def driver(monkeypatch):
    # Restore the previous import search path when pytest finishes this test.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    # Use the production fold construction and selection functions.
    return importlib.import_module("run_cross_circuit")


# Intercept actual selector calls so a split leaking even one related circuit is visible.
def test_nested_family_isolation_and_weighting(driver, monkeypatch):
    # Encode each circuit identity in its toy matrix to expose the selector's full data flow.
    ids = {"c432": 1, "c880": 2, "c499": 3, "c1355": 4}
    # Keep the related implementations together in both inner and outer folds.
    families = [["c432"], ["c880"], ["c499", "c1355"]]
    # Use different full-universe denominators so accidental pooling can be detected.
    pools = {k: driver.TrainingPool(np.array([[v]]), np.array([v]), [[v]], 10 * v) for k, v in ids.items()}
    # Define two nominal ridge settings with opposing preferences on the two validation families.
    grid = [{"alpha": 1}, {"alpha": 2}]
    # Use the same selector interface as the full experiment.
    config = {"models": {"ridge": grid}, "model_seed": 1, "validation_tie_seed": 2, "validation_budgets": [1]}
    # Verify that each development circuit is held exactly once and excluded as a whole group.
    splits = list(driver.family_splits(families))
    # Flatten held circuits only for this independent membership assertion.
    assert [name for _, held in splits for name in held] == list(ids)
    # Inspect the fold that holds out c432 and trains on the other two families.
    training, _ = splits[0]
    # Capture every actual inner-validation comparison in the production selection call.
    observed = []

    # Return known trial utilities without allowing hidden rows to pass through the interface.
    def spy(method, params, x, y, val_x, labels, budgets, denominator, model_seed, tie_seed):
        # Read circuit identity directly from the synthetic validation matrix.
        circuit_id = int(val_x[0, 0])
        # Require exactly the other eligible family in the training matrix.
        expected = [3, 4] if circuit_id == 2 else [2]
        # Check both training features and the targets aligned to them.
        assert x.ravel().tolist() == expected and y.tolist() == expected
        # Ensure whole fault sets and the denominator belong to that circuit alone.
        assert labels == [[circuit_id]] and denominator == 10 * circuit_id
        # Record the validation matrix actually used by the code.
        observed.append(circuit_id)
        # Give the singleton a stronger preference for the first trial than either paired member's preference for the second.
        values = [1.0, 0.0] if circuit_id == 2 else [0.0, 0.8]
        # Return two actual metrics in the selector's public evidence format.
        return {}, [{"coverage_score": value, "count_rmse": 0.0} for value in values]

    # Replace only the numerical trial runner, retaining the production split and aggregation.
    monkeypatch.setattr(driver, "select_parameters", spy)
    # Apply the same outer data restriction used by the real runner.
    winners, evidence = driver.select_settings(driver.subset(pools, training), training, config)
    # C432 must never occur in either side of any inner validation for its outer fold.
    assert observed == [2, 3, 4]
    # Equal family weights select the first trial; incorrectly weighting by circuit would select the second.
    assert winners["ridge"] == grid[0]
    # Hand-compute the two equally weighted mean coverage fractions.
    np.testing.assert_allclose(evidence["ridge"]["family_means"], [[0.5, 0.0], [0.4, 0.0]])


# Confirm the stored independent Verilog checks cover the actual parsed development circuits.
def test_new_benchmark_evidence(driver):
    # Load the same declared reference sample and circuit membership used at run time.
    spec = driver.ranking.read_json(ROOT / driver.PROTOCOL)
    # Assert circuit roles explicitly, including exclusion of the untouched final benchmark.
    assert spec["families"] == [["c432"], ["c880"], ["c499", "c1355"]]
    # Pin measured structural dimensions and complete fault-universe counts.
    expected = {"c499": (41, 32, 202, 998), "c880": (60, 26, 383, 1760), "c1355": (41, 32, 546, 2710)}
    # Exercise the real provenance, reference-sample and fault-identity guards on every new file.
    for name, dims in expected.items():
        # This path requires current netlist and simulator hashes plus zero independent mismatches.
        circuit, universe, reference = driver.checked_circuit(name, spec)
        # Verify the port counts, gate definitions and full stem-and-branch universe.
        assert (len(circuit.inputs), len(circuit.outputs), len(circuit.gates), len(universe)) == dims
        # Check both extremes and all sixteen independent random vectors were actually distinct.
        assert len(reference) == 18
