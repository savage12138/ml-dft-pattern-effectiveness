"""Truth-table and independent-equation checks of fault-free simulation."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from dft_effectiveness import parse_bench, read_bench, simulate

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("AND", (0, 0, 0, 1)),
        ("NAND", (1, 1, 1, 0)),
        ("OR", (0, 1, 1, 1)),
        ("NOR", (1, 0, 0, 0)),
        ("XOR", (0, 1, 1, 0)),
        ("XNOR", (1, 0, 0, 1)),
    ],
)
def test_two_input_gate_truth_tables(kind, expected):
    circuit = parse_bench(f"INPUT(a)\nINPUT(b)\nOUTPUT(y)\ny = {kind}(a, b)")
    assert tuple(simulate(circuit, bits)["y"] for bits in product((0, 1), repeat=2)) == expected


@pytest.mark.parametrize(("kind", "expected"), [("NOT", (1, 0)), ("BUF", (0, 1)), ("BUFF", (0, 1))])
def test_unary_gate_truth_tables(kind, expected):
    circuit = parse_bench(f"INPUT(a)\nOUTPUT(y)\ny = {kind}(a)")
    assert tuple(simulate(circuit, [bit])["y"] for bit in (0, 1)) == expected


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("AND", (0, 0, 0, 0, 0, 0, 0, 1)),
        ("NAND", (1, 1, 1, 1, 1, 1, 1, 0)),
        ("OR", (0, 1, 1, 1, 1, 1, 1, 1)),
        ("NOR", (1, 0, 0, 0, 0, 0, 0, 0)),
        ("XOR", (0, 1, 1, 0, 1, 0, 0, 1)),
        ("XNOR", (1, 0, 0, 1, 0, 1, 1, 0)),
    ],
)
def test_three_input_gate_truth_tables(kind, expected):
    circuit = parse_bench(f"INPUT(a)\nINPUT(b)\nINPUT(c)\nOUTPUT(y)\ny = {kind}(a,b,c)")
    assert tuple(simulate(circuit, bits)["y"] for bits in product((0, 1), repeat=3)) == expected


@pytest.mark.parametrize("bits", list(product((0, 1), repeat=5)))
def test_c17_against_independently_simplified_equations(bits):
    circuit = read_bench(ROOT / "data/raw/c17.bench")
    a, b, c, d, e = bits  # source input order: 1, 2, 3, 6, 7
    # De Morgan expansion of the output cones, without the simulator's gate evaluator.
    expected = (int((a and c) or (b and not (c and d))), int((b or e) and not (c and d)))
    values = simulate(circuit, bits)
    assert tuple(values[node] for node in circuit.outputs) == expected
    assert set(values) == set(circuit.signals)
    assert all(type(value) is int and value in (0, 1) for value in values.values())


def test_reordering_gate_definitions_does_not_change_results():
    text = (ROOT / "data/raw/c17.bench").read_text()
    ports = [line for line in text.splitlines() if line.startswith(("INPUT", "OUTPUT"))]
    gates = [line for line in text.splitlines() if "=" in line]
    original = parse_bench(text)
    reversed_gates = parse_bench("\n".join(ports + gates[::-1]))
    for bits in product((0, 1), repeat=5):
        assert simulate(original, bits) == simulate(reversed_gates, bits)


def test_input_mapping_positional_order_and_numpy_integer_patterns():
    circuit = parse_bench("INPUT(b)\nINPUT(a)\nOUTPUT(y)\ny = NOT(b)")
    expected = {"b": 0, "a": 1, "y": 1}
    assert simulate(circuit, {"a": 1, "b": 0}) == expected
    assert simulate(circuit, [False, True]) == expected
    assert simulate(circuit, np.array([0, 1], dtype=np.uint8)) == expected


@pytest.mark.parametrize(
    "pattern",
    [[], [0, 1], [2], [-1], [0.0], [float("nan")], ["0"], "0", {}, {"wrong": 0}, {"a": 0, "b": 1}],
)
def test_invalid_patterns_are_rejected(pattern):
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    with pytest.raises(ValueError):
        simulate(circuit, pattern)


def test_repeated_fanins_and_direct_primary_output():
    circuit = parse_bench("INPUT(a)\nOUTPUT(a)\nOUTPUT(y)\ny = XOR(a, a)")
    assert simulate(circuit, [0]) == {"a": 0, "y": 0}
    assert simulate(circuit, [1]) == {"a": 1, "y": 0}


def test_patterns_do_not_share_mutable_signal_state():
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    first = simulate(circuit, [0])
    assert simulate(circuit, [1])["y"] == 0
    first["y"] = 0
    assert simulate(circuit, [0])["y"] == 1
