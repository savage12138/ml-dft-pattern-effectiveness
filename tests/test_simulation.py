"""Truth-table and independent-equation checks of fault-free simulation."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from dft_effectiveness import parse_bench, read_bench, simulate

# Find the repository root by moving two levels up from this file.
ROOT = Path(__file__).resolve().parents[1]


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize(
    # Supply the next value or argument in the operation begun above.
    ("kind", "expected"),
    # Begin an ordered list of the entries below.
    [
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("AND", (0, 0, 0, 1)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("NAND", (1, 1, 1, 0)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("OR", (0, 1, 1, 1)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("NOR", (1, 0, 0, 0)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("XOR", (0, 1, 1, 0)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("XNOR", (1, 0, 0, 1)),
    # Finish the ordered collection of entries begun above.
    ],
# Close the function arguments or grouped expression begun above.
)
# Check that two input gate truth tables.
def test_two_input_gate_truth_tables(kind, expected):
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench(f"INPUT(a)\nINPUT(b)\nOUTPUT(y)\ny = {kind}(a, b)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert tuple(simulate(circuit, bits)["y"] for bits in product((0, 1), repeat=2)) == expected


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize(("kind", "expected"), [("NOT", (1, 0)), ("BUF", (0, 1)), ("BUFF", (0, 1))])
# Check that unary gate truth tables.
def test_unary_gate_truth_tables(kind, expected):
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench(f"INPUT(a)\nOUTPUT(y)\ny = {kind}(a)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert tuple(simulate(circuit, [bit])["y"] for bit in (0, 1)) == expected


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize(
    # Supply the next value or argument in the operation begun above.
    ("kind", "expected"),
    # Begin an ordered list of the entries below.
    [
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("AND", (0, 0, 0, 0, 0, 0, 0, 1)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("NAND", (1, 1, 1, 1, 1, 1, 1, 0)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("OR", (0, 1, 1, 1, 1, 1, 1, 1)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("NOR", (1, 0, 0, 0, 0, 0, 0, 0)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("XOR", (0, 1, 1, 0, 1, 0, 0, 1)),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("XNOR", (1, 0, 0, 1, 0, 1, 1, 0)),
    # Finish the ordered collection of entries begun above.
    ],
# Close the function arguments or grouped expression begun above.
)
# Check that three input gate truth tables.
def test_three_input_gate_truth_tables(kind, expected):
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench(f"INPUT(a)\nINPUT(b)\nINPUT(c)\nOUTPUT(y)\ny = {kind}(a,b,c)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert tuple(simulate(circuit, bits)["y"] for bits in product((0, 1), repeat=3)) == expected


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize("bits", list(product((0, 1), repeat=5)))
# Check that c17 against independently simplified equations.
def test_c17_against_independently_simplified_equations(bits):
    # Load or construct the circuit used by the following simulation or check.
    circuit = read_bench(ROOT / "data/raw/c17.bench")
    # Supply the next value or argument in the operation begun above.
    a, b, c, d, e = bits  # source input order: 1, 2, 3, 6, 7
    # De Morgan expansion of the output cones, without the simulator's gate evaluator.
    expected = (int((a and c) or (b and not (c and d))), int((b or e) and not (c and d)))
    # Calculate and store the simulator result for comparison or display.
    values = simulate(circuit, bits)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert tuple(values[node] for node in circuit.outputs) == expected
    # Require this result to match the stated expectation; otherwise fail the check.
    assert set(values) == set(circuit.signals)
    # Require this result to match the stated expectation; otherwise fail the check.
    assert all(type(value) is int and value in (0, 1) for value in values.values())


# Check that reordering gate definitions does not change results.
def test_reordering_gate_definitions_does_not_change_results():
    # Configure this call's text option.
    text = (ROOT / "data/raw/c17.bench").read_text()
    # Store ports for use in the following steps.
    ports = [line for line in text.splitlines() if line.startswith(("INPUT", "OUTPUT"))]
    # Store gates for use in the following steps.
    gates = [line for line in text.splitlines() if "=" in line]
    # Store original for use in the following steps.
    original = parse_bench(text)
    # Store reversed gates for use in the following steps.
    reversed_gates = parse_bench("\n".join(ports + gates[::-1]))
    # Repeat the indented steps for each item in this sequence.
    for bits in product((0, 1), repeat=5):
        # Require this result to match the stated expectation; otherwise fail the check.
        assert simulate(original, bits) == simulate(reversed_gates, bits)


# Check that input mapping positional order and numpy integer patterns.
def test_input_mapping_positional_order_and_numpy_integer_patterns():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(b)\nINPUT(a)\nOUTPUT(y)\ny = NOT(b)")
    # Store the independent expected values for the comparison below.
    expected = {"b": 0, "a": 1, "y": 1}
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, {"a": 1, "b": 0}) == expected
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, [False, True]) == expected
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, np.array([0, 1], dtype=np.uint8)) == expected


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize(
    # Include this literal name or text in the surrounding collection.
    "pattern",
    # Supply the next value or argument in the operation begun above.
    [[], [0, 1], [2], [-1], [0.0], [float("nan")], ["0"], "0", {}, {"wrong": 0}, {"a": 0, "b": 1}],
# Close the function arguments or grouped expression begun above.
)
# Check that invalid patterns are rejected.
def test_invalid_patterns_are_rejected(pattern):
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    # Expect the enclosed invalid operation to raise the specified error.
    with pytest.raises(ValueError):
        # Run the operation being checked with the specified input data.
        simulate(circuit, pattern)


# Check that repeated fanins and direct primary output.
def test_repeated_fanins_and_direct_primary_output():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(a)\nOUTPUT(y)\ny = XOR(a, a)")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, [0]) == {"a": 0, "y": 0}
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, [1]) == {"a": 1, "y": 0}


# Check that patterns do not share mutable signal state.
def test_patterns_do_not_share_mutable_signal_state():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    # Store first for use in the following steps.
    first = simulate(circuit, [0])
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, [1])["y"] == 0
    # Supply the next value or argument in the operation begun above.
    first["y"] = 0
    # Require this result to match the stated expectation; otherwise fail the check.
    assert simulate(circuit, [0])["y"] == 1
