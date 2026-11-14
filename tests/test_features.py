"""Check feature meanings with hand calculations and label-independent dataset generation."""

import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import dft_effectiveness
import dft_effectiveness.faults as fault_module
import dft_effectiveness.features as feature_module
from dft_effectiveness.features import (
    FEATURE_NAMES,
    PATTERN_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
    FeatureExtractor,
)
from dft_effectiveness.netlist import parse_bench, read_bench

# Locate benchmark fixtures and the command-line entry point relative to this test file.
ROOT = Path(__file__).resolve().parents[1]
# Define a two-gate circuit whose values and structural weights can be calculated by hand.
TINY = "INPUT(a)\nINPUT(b)\nOUTPUT(y)\nn = AND(a, b)\ny = NOT(n)"


# Verify the complete schema against an independent hand calculation.
def test_hand_calculated_two_gate_features():
    # Evaluate a=1, b=0, giving n=0 and y=1.
    actual = FeatureExtractor(parse_bench(TINY)).extract((1, 0))
    # Begin with zero for groups absent from this tiny circuit.
    expected = dict.fromkeys(FEATURE_NAMES, 0.0)
    # Fill in the independently calculated nonzero features.
    expected.update(
        # Begin a dictionary that associates field names with their values.
        {
            # Count the two primary inputs.
            "input_count": 2.0,
            # Count the single output port.
            "output_count": 1.0,
            # Count the AND and NOT gates.
            "gate_count": 2.0,
            # Count signals a, b, n, and y.
            "signal_count": 4.0,
            # The inverter is two gates away from the primary inputs.
            "max_depth": 2.0,
            # The two gates have two pins and one pin, respectively.
            "mean_gate_fanin": 1.5,
            # Each signal drives one receiver, counting the output port.
            "mean_signal_fanout": 1.0,
            # One of the two gates is AND.
            "gate_fraction_and": 0.5,
            # One of the two gates is NOT.
            "gate_fraction_not": 0.5,
            # Depth one belongs to the middle third when maximum depth is two.
            "depth_fraction_middle": 0.5,
            # Depth two belongs to the final third.
            "depth_fraction_late": 0.5,
            # One of the two primary inputs is one.
            "input_one_fraction": 0.5,
            # One of the two gate outputs is one.
            "gate_output_one_fraction": 0.5,
            # The sole observed output is one.
            "output_one_fraction": 1.0,
            # Equal receiver weights give two ones among four signals.
            "fanout_weighted_one_fraction": 0.5,
            # Depth weights give (1*0 + 2*1) / (1+2).
            "depth_weighted_one_fraction": 2 / 3,
            # The only inverter output is one.
            "gate_one_fraction_not": 1.0,
            # The only late gate output is one.
            "depth_one_fraction_late": 1.0,
            # Finish the independent expected record.
        }
    # Close the function arguments or grouped expression begun above.
    )
    # Check every field, including absent groups and the zero-valued AND output.
    assert actual == pytest.approx(expected)
    # Require stable numeric column order for later dataset assembly.
    assert tuple(actual) == FEATURE_NAMES
    # Check that raw counts and proportions are all finite floating-point numbers.
    assert all(type(value) is float and math.isfinite(value) for value in actual.values())


# Count repeated pins, output-port receivers, and unused inputs explicitly.
def test_receiver_weights_include_repeated_pins_and_output_ports():
    # Signal a drives two XOR pins and an output port; unused drives no receivers.
    circuit = parse_bench("INPUT(a)\nINPUT(unused)\nOUTPUT(a)\nOUTPUT(y)\ny = XOR(a,a)")
    # Repeated equal inputs make the XOR output zero.
    actual = FeatureExtractor(circuit).extract((1, 0))
    # The fanouts are three for a, zero for unused, and one for y.
    assert actual["mean_signal_fanout"] == pytest.approx(4 / 3)
    # Only one of three signals has multiple receivers.
    assert actual["fanout_signal_fraction"] == pytest.approx(1 / 3)
    # The high-valued a contributes three of the four receiver weights.
    assert actual["fanout_weighted_one_fraction"] == 0.75
    # Only the gate output has positive depth, and its value is zero.
    assert actual["depth_weighted_one_fraction"] == 0.0
    # The two output ports observe one and zero.
    assert actual["output_one_fraction"] == 0.5


# Confirm that legal circuits without gates still produce finite feature records.
def test_gate_free_circuit_and_empty_groups():
    # Observe one primary input directly, leaving the second input unused.
    actual = FeatureExtractor(parse_bench("INPUT(a)\nINPUT(b)\nOUTPUT(a)")).extract((1, 0))
    # No gate lies between any input and signal.
    assert actual["max_depth"] == actual["gate_count"] == 0.0
    # Every gate-type and depth-group fraction is zero in this circuit.
    assert all(value == 0 for name, value in actual.items() if name.startswith(("gate_", "depth_")))
    # Only a drives an output port, so its high value receives the entire weight.
    assert actual["fanout_weighted_one_fraction"] == 1.0
    # Empty groups must never produce NaN or infinity.
    assert all(math.isfinite(value) for value in actual.values())


# Test exact normalized-depth boundaries without relying on floating-point rounding.
def test_three_depth_intervals():
    # A three-buffer chain places one gate in each normalized-depth interval.
    circuit = parse_bench("INPUT(a)\nOUTPUT(z)\nx=BUF(a)\ny=BUFF(x)\nz=BUF(y)")
    # Every buffer carries the high primary input.
    actual = FeatureExtractor(circuit).extract((1,))
    # Check all three groups with independently known equal membership.
    for group in ("early", "middle", "late"):
        # Each group contains one of three gates.
        assert actual[f"depth_fraction_{group}"] == pytest.approx(1 / 3)
        # The single signal in each group is high.
        assert actual[f"depth_one_fraction_{group}"] == 1.0
    # Both BUF and its BENCH alias BUFF must contribute to the same type group.
    assert actual["gate_fraction_buf"] == actual["gate_one_fraction_buf"] == 1.0


# Ensure irrelevant naming and statement ordering do not become hidden model inputs.
def test_renaming_and_gate_definition_order_do_not_change_features():
    # Prepare the original two-level circuit.
    original = FeatureExtractor(parse_bench(TINY))
    # Rename every signal and put the receiving gate before its driver in the source text.
    renamed = FeatureExtractor(parse_bench("INPUT(p)\nINPUT(q)\nOUTPUT(r)\nr=NOT(s)\ns=AND(p,q)"))
    # Compare all input combinations, independently of source names and declaration order of gates.
    for bits in ((0, 0), (0, 1), (1, 0), (1, 1)):
        # The loader sorts dependencies and features summarize topology and values only.
        assert original.extract(bits) == renamed.extract(bits)


# Check record isolation and absence of fitting or cross-pattern state.
def test_results_are_fresh_order_independent_and_accept_named_inputs():
    # Prepare one extractor reused for several independent candidate evaluations.
    extractor = FeatureExtractor(parse_bench(TINY))
    # Save an initial record to compare after intervening evaluations.
    expected = extractor.extract((1, 0))
    # Named inputs may be supplied in a different dictionary order.
    assert extractor.extract({"b": 0, "a": 1}) == expected
    # Mutate a caller-owned result to check that the extractor's cache cannot be changed through it.
    changed = extractor.extract((1, 0))
    # Deliberately overwrite a cached structural value in the returned copy.
    changed["input_count"] = -10.0
    # Evaluate a different pattern between two copies of the original candidate.
    extractor.extract((1, 1))
    # Neither previous patterns nor caller mutations may alter the repeated result.
    assert extractor.extract((1, 0)) == expected


# Apply the same input-validation contract as healthy simulation, including rejecting label fields.
@pytest.mark.parametrize(
    # Supply this readable text, inserting calculated values where braces appear.
    "pattern", [(1,), (1, 2), (1, 0.5), {"a": 1, "b": 0, "detection_count": 4}]
# Close the function arguments or grouped expression begun above.
)
# Require invalid vectors and extra dictionary keys to fail before features are returned.
def test_invalid_patterns_are_rejected(pattern):
    # The healthy simulator reports malformed inputs as ValueError.
    with pytest.raises(ValueError):
        # Pass the invalid candidate through the public feature API.
        FeatureExtractor(parse_bench(TINY)).extract(pattern)


# Verify the schema has fixed width across circuits with different signal counts.
@pytest.mark.parametrize("name", ["c17", "c432"])
# Require the same feature names for both available original benchmarks.
def test_fixed_schema_across_benchmarks(name):
    # Load the selected original benchmark without changing its source bytes.
    circuit = read_bench(ROOT / f"data/raw/{name}.bench")
    # Evaluate a full-width zero vector for this circuit.
    actual = FeatureExtractor(circuit).extract((0,) * len(circuit.inputs))
    # Structural context contributes nineteen fixed columns.
    assert len(STATIC_FEATURE_NAMES) == 19
    # Healthy pattern statistics contribute sixteen fixed columns.
    assert len(PATTERN_FEATURE_NAMES) == 16
    # Every circuit must return the same thirty-five columns in the same order.
    assert tuple(actual) == FEATURE_NAMES and len(actual) == 35


# Check the operational boundary between feature extraction and fault simulation.
def test_extraction_calls_healthy_simulator_once_and_never_fault_simulation(monkeypatch):
    # Make any accidental fault-simulator call fail immediately.
    forbidden = Mock(side_effect=AssertionError("Feature extraction must not simulate faults"))
    # Cover public fault APIs and the serial internal evaluator.
    names = (
        # Include this literal name or text in the surrounding collection.
        "fault_universe",
        # Include this literal name or text in the surrounding collection.
        "simulate_fault",
        # Include this literal name or text in the surrounding collection.
        "detect_faults",
        # Include this literal name or text in the surrounding collection.
        "detect_faults_serial",
        # Include this literal name or text in the surrounding collection.
        "deductive_output_faults",
        # Include this literal name or text in the surrounding collection.
        "_fault_outputs",
    # Close the function arguments or grouped expression begun above.
    )
    # Replace both module attributes and package-level aliases where they exist.
    for module in (fault_module, dft_effectiveness):
        # Prevent every available entry point from silently doing fault-based work.
        for name in names:
            # The private evaluator is not exposed at package level.
            if hasattr(module, name):
                # Replace this fault-related callable with the rejecting spy.
                monkeypatch.setattr(module, name, forbidden)
    # Wrap the real healthy simulator so its invocation count can be checked.
    healthy = Mock(wraps=feature_module.simulate)
    # Observe the exact function used by the feature module.
    monkeypatch.setattr(feature_module, "simulate", healthy)
    # Extract one legal pattern with all fault APIs disabled.
    FeatureExtractor(parse_bench(TINY)).extract((1, 0))
    # Exactly one healthy simulation is needed per candidate.
    healthy.assert_called_once()
    # No fault simulation or fault-universe enumeration is allowed.
    forbidden.assert_not_called()


# Exercise the actual CLI with duplicate candidates and no label files.
def test_cli_reproducibility_metadata_and_duplicate_retention(tmp_path):
    # Use two inputs so saved vectors exercise leading-zero preservation.
    bench = tmp_path / "tiny.bench"
    # A two-input XOR gives known output and weighted statistics for every candidate.
    bench.write_text("INPUT(a)\nINPUT(b)\nOUTPUT(y)\ny=XOR(a,b)\n")
    # Keep all generated artifacts inside the disposable test directory.
    output = tmp_path / "processed"
    # Put the compact report outside the repository's committed results directory.
    summary = tmp_path / "summary.json"
    # Twelve vectors over four possible inputs guarantee duplicates that must be retained.
    command = [
        # Supply the next value or argument in the operation begun above.
        sys.executable,
        # Supply the next value or argument in the operation begun above.
        str(ROOT / "scripts/extract_features.py"),
        # Include this literal name or text in the surrounding collection.
        "--bench",
        # Supply the next value or argument in the operation begun above.
        str(bench),
        # Include this literal name or text in the surrounding collection.
        "--count",
        # Include this literal name or text in the surrounding collection.
        "12",
        # Include this literal name or text in the surrounding collection.
        "--seed",
        # Include this literal name or text in the surrounding collection.
        "91",
        # Include this literal name or text in the surrounding collection.
        "--output-dir",
        # Supply the next value or argument in the operation begun above.
        str(output),
        # Include this literal name or text in the surrounding collection.
        "--summary",
        # Supply the next value or argument in the operation begun above.
        str(summary),
    # Finish the ordered collection of entries begun above.
    ]
    # Run from outside the repository to verify path handling and label independence.
    subprocess.run(command, check=True, capture_output=True, text=True, cwd=tmp_path)
    # Save exact bytes for the deterministic repeat check below.
    first_bytes = (output / "tiny_features.csv").read_bytes()
    # Read all CSV fields as text so candidate leading zeros are preserved.
    with (output / "tiny_features.csv").open(newline="") as handle:
        # Materialize rows for identity, feature, and retention checks.
        rows = list(csv.DictReader(handle))
    # Reproduce the specified generator independently of the production helper.
    rng = random.Random(91)
    # Generate every candidate in the original input declaration order.
    expected_bits = ["".join(str(rng.randrange(2)) for _ in range(2)) for _ in range(12)]
    # All twelve records must remain, with stable original candidate IDs.
    assert [int(row["pattern_id"]) for row in rows] == list(range(12))
    # Check the actual bit strings, including duplicates and leading zeros.
    assert [row["inputs"] for row in rows] == expected_bits
    # Metadata and thirty-five numeric features are the entire CSV schema.
    assert tuple(rows[0]) == ("pattern_id", "inputs") + FEATURE_NAMES
    # Check output values against direct two-input XOR arithmetic.
    for row in rows:
        # Decode just the candidate bits, without calling the circuit simulator.
        a, b = map(int, row["inputs"])
        # XOR is high exactly when the two bits differ.
        assert float(row["output_one_fraction"]) == (a + b) % 2
    # Inspect the report's source fingerprints and retention counts.
    report = json.loads(summary.read_text())
    # Distinct-pattern count is descriptive and must not reduce the candidate count.
    assert (
        # Continue the expected-result comparison begun above.
        report["candidate_count"] == 12
        # Require this additional condition to be true as well.
        and report["unique_patterns"] == len(set(expected_bits)) < 12
    # Close the function arguments or grouped expression begun above.
    )
    # The report must identify the exact generated CSV bytes.
    assert report["feature_csv_sha256"] == hashlib.sha256(first_bytes).hexdigest()
    # The ordered candidate digest must cover both IDs and input strings.
    candidates = [{"pattern_id": i, "inputs": bits} for i, bits in enumerate(expected_bits)]
    # Use the documented serialization contract to verify the digest independently.
    assert (
        # Continue the expected-result comparison begun above.
        report["candidates_sha256"]
        # Continue the expected-result comparison begun above.
        == hashlib.sha256(json.dumps(candidates, sort_keys=True).encode()).hexdigest()
    # Close the function arguments or grouped expression begun above.
    )
    # Every reported implementation fingerprint must match the actual source used.
    for name, digest in report["source_sha256"].items():
        # Read source bytes directly to detect stale or incorrectly attributed provenance.
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    # Regenerate the same candidate pool, allowing only runtime fields to vary.
    subprocess.run(command, check=True, capture_output=True, text=True, cwd=tmp_path)
    # The complete feature CSV must be byte-for-byte identical on repetition.
    assert (output / "tiny_features.csv").read_bytes() == first_bytes
    # The ignored sidecar must exactly match the compact report from this same run.
    assert json.loads((output / "tiny_features_metadata.json").read_text()) == json.loads(
        # Continue the expected-result comparison begun above.
        summary.read_text()
    # Close the function arguments or grouped expression begun above.
    )
