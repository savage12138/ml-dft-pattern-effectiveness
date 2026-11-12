"""Hand-checkable detection cases, fanout isolation, and exhaustive c17 checks."""

import json
from itertools import product
from pathlib import Path

import pytest

from dft_effectiveness import (
    Fault,
    detect_faults,
    fault_universe,
    parse_bench,
    read_bench,
    simulate_fault,
)

# Find the repository root by moving two levels up from this file.
ROOT = Path(__file__).resolve().parents[1]


# Check that original benchmark universe counts.
def test_original_benchmark_universe_counts():
    # Repeat the indented steps for each item in this sequence.
    for name, stems, branches in (("c17", 11, 6), ("c432", 196, 236)):
        # Load or construct the circuit used by the following simulation or check.
        circuit = read_bench(ROOT / f"data/raw/{name}.bench")
        # Store faults for use in the following steps.
        faults = fault_universe(circuit)
        # Require the expected count; a different value makes this correctness check fail.
        assert len(faults) == 2 * (stems + branches)
        # Require the expected count; a different value makes this correctness check fail.
        assert len({fault.id for fault in faults}) == len(faults)
        # Require this result to match the stated expectation; otherwise fail the check.
        assert sum(fault.site.startswith("stem:") for fault in faults) == 2 * stems
        # Require this result to match the stated expectation; otherwise fail the check.
        assert {fault.stuck_at for fault in faults} == {0, 1}


# Check that buffer detections are known by hand.
def test_buffer_detections_are_known_by_hand():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = BUF(a)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert detect_faults(circuit, [0]) == {Fault("stem:a", 1), Fault("stem:y", 1)}
    # Require this result to match the stated expectation; otherwise fail the check.
    assert detect_faults(circuit, [1]) == {Fault("stem:a", 0), Fault("stem:y", 0)}


# Check that unactivated and unpropagated faults are not detected.
def test_unactivated_and_unpropagated_faults_are_not_detected():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nINPUT(b)\nOUTPUT(y)\ny = AND(a,b)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert detect_faults(circuit, [0, 0]) == {Fault("stem:y", 1)}
    # Require this result to match the stated expectation; otherwise fail the check.
    assert detect_faults(circuit, [1, 1]) == {
        # Continue the expected-result comparison begun above.
        Fault("stem:a", 0),
        # Continue the expected-result comparison begun above.
        Fault("stem:b", 0),
        # Continue the expected-result comparison begun above.
        Fault("stem:y", 0),
    # Finish the named collection of fields begun above.
    }


# Check that fanout stem and each branch have distinct effects.
def test_fanout_stem_and_each_branch_have_distinct_effects():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\nOUTPUT(z)\ny = BUF(a)\nz = NOT(a)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("stem:a", 1)) == (1, 0)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("pin:y:0", 1)) == (1, 1)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("pin:z:0", 1)) == (0, 0)


# Check that output branch does not change downstream gate.
def test_output_branch_does_not_change_downstream_gate():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    # Require the expected count; a different value makes this correctness check fail.
    assert len(fault_universe(circuit)) == 8
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("stem:a", 1)) == (1, 0)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("output:a", 1)) == (1, 1)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("pin:y:0", 1)) == (0, 0)


# Check that repeated pins remain separate fault sites.
def test_repeated_pins_remain_separate_fault_sites():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = XOR(a,a)")
    # Require the expected count; a different value makes this correctness check fail.
    assert len(fault_universe(circuit)) == 8
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("stem:a", 1)) == (0,)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("pin:y:0", 1)) == (1,)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate_fault(circuit, [0], Fault("pin:y:1", 1)) == (1,)


# Check that disconnected input faults stay in universe.
def test_disconnected_input_faults_stay_in_universe():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nINPUT(unused)\nOUTPUT(a)")
    # Require the expected count; a different value makes this correctness check fail.
    assert len(fault_universe(circuit)) == 4
    # Require this result to match the stated expectation; otherwise fail the check.
    assert detect_faults(circuit, [0, 0]) == {Fault("stem:a", 1)}


# Check that pattern labels do not depend on order or repeat calls.
def test_pattern_labels_do_not_depend_on_order_or_repeat_calls():
    # Load or construct the circuit used by the following simulation or check.
    circuit = read_bench(ROOT / "data/raw/c17.bench")
    # Prepare the input bit pattern or pattern collection for this calculation.
    patterns = list(product((0, 1), repeat=5))
    # Store forward for use in the following steps.
    forward = {bits: detect_faults(circuit, bits) for bits in patterns}
    # Store backward for use in the following steps.
    backward = {bits: detect_faults(circuit, bits) for bits in reversed(patterns)}
    # Require this result to match the stated expectation; otherwise fail the check.
    assert forward == backward
    # Require this result to match the stated expectation; otherwise fail the check.
    assert detect_faults(circuit, patterns[0]) == forward[patterns[0]]
    # Require the expected count; a different value makes this correctness check fail.
    assert len(set().union(*forward.values())) == 34


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize(
    # Supply this readable text, inserting calculated values where braces appear.
    "fault", [Fault("stem:missing", 0), Fault("pin:y:0", 0), Fault("output:y", 1)]
# Close the function arguments or grouped expression begun above.
)
# Check that invalid sites are rejected.
def test_invalid_sites_are_rejected(fault):
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = BUF(a)")
    # Expect the enclosed invalid operation to raise the specified error.
    with pytest.raises(ValueError, match="universe"):
        # Supply the next value or argument in the operation begun above.
        simulate_fault(circuit, [0], fault)


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize("value", [-1, 2, 0.5, "0"])
# Check that nonbinary fault values are rejected.
def test_nonbinary_fault_values_are_rejected(value):
    # Expect the enclosed invalid operation to raise the specified error.
    with pytest.raises(ValueError, match="integral"):
        # Supply the next value or argument in the operation begun above.
        Fault("stem:a", value)


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize("pattern", [[], [2], [0.0], {"wrong": 0}])
# Check that fault simulation enforces input validation.
def test_fault_simulation_enforces_input_validation(pattern):
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    # Expect the enclosed invalid operation to raise the specified error.
    with pytest.raises(ValueError):
        # Supply the next value or argument in the operation begun above.
        simulate_fault(circuit, pattern, Fault("stem:a", 0))
    # Expect the enclosed invalid operation to raise the specified error.
    with pytest.raises(ValueError):
        # Supply the next value or argument in the operation begun above.
        detect_faults(circuit, pattern)


# Check that all c17 detection sets match saved independent verilog results.
def test_all_c17_detection_sets_match_saved_independent_verilog_results():
    # Collect or load the named result fields used to document this run.
    report = json.loads((ROOT / "results/c17_fault_validation.json").read_text())
    # Load or construct the circuit used by the following simulation or check.
    circuit = read_bench(ROOT / "data/raw/c17.bench")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert report["mismatch_count"] == 0
    # Require this result to match the stated expectation; otherwise fail the check.
    assert report["patterns_checked"] == 32
    # Require this result to match the stated expectation; otherwise fail the check.
    assert report["output_vectors_compared"] == 1120
    # Repeat the indented steps for each item in this sequence.
    for row in report["pattern_detections"]:
        # Store detected for use in the following steps.
        detected = detect_faults(circuit, tuple(map(int, row["pattern"])))
        # Require this result to match the stated expectation; otherwise fail the check.
        assert {fault.id for fault in detected} == set(row["detected_faults"])
