"""Netlist checks that prevent silent changes to circuit interpretation."""

from collections import Counter
from pathlib import Path

import pytest

from dft_effectiveness import NetlistError, parse_bench, read_bench

ROOT = Path(__file__).resolve().parents[1]


def test_c17_ports_and_gates():
    circuit = read_bench(ROOT / "data/raw/c17.bench")
    assert circuit.inputs == ("1", "2", "3", "6", "7")
    assert circuit.outputs == ("22", "23")
    assert len(circuit.signals) == 11
    assert Counter(gate.kind for gate in circuit.gates) == {"NAND": 6}


def test_c432_uses_definitions_not_inaccurate_header():
    circuit = read_bench(ROOT / "data/raw/c432.bench")
    assert (len(circuit.inputs), len(circuit.outputs), len(circuit.gates)) == (36, 7, 160)
    assert len(circuit.signals) == 196
    assert Counter(gate.kind for gate in circuit.gates) == {
        "NOT": 40,
        "NAND": 79,
        "NOR": 19,
        "AND": 4,
        "XOR": 18,
    }


def test_comments_whitespace_forward_references_and_port_order():
    circuit = parse_bench(
        """# Deliberately list output gate before its dependency.
        INPUT(b)
        INPUT(a) # positional order must remain b, a
        OUTPUT(y)
        OUTPUT(z)
        y = nand(z, b)
        z = BUFF( a )
        """
    )
    assert circuit.inputs == ("b", "a")
    assert circuit.outputs == ("y", "z")
    assert tuple(gate.output for gate in circuit.gates) == ("z", "y")
    assert circuit.gates[0].kind == "BUF"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("INPUT(a)\nINPUT(a)\nOUTPUT(a)", "duplicate INPUT"),
        ("INPUT(a)\nOUTPUT(a)\nOUTPUT(a)", "duplicate OUTPUT"),
        ("INPUT(a)\nOUTPUT(a)\na = NOT(a)", "multiple drivers"),
        ("a = NOT(b)\nINPUT(a)\nINPUT(b)\nOUTPUT(a)", "multiple drivers"),
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(a)\ny = BUF(a)", "multiple drivers"),
        ("INPUT(a)\nOUTPUT(y)\ny = AND(a, absent)", "undefined signals"),
        ("INPUT(a)\nOUTPUT(absent)", "undefined outputs"),
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(z)\nz = NOT(y)", "combinational cycle"),
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(y)", "combinational cycle"),
        ("INPUT(a)\nOUTPUT(y)\ny = DFF(a)", "unsupported gate DFF"),
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(a, a)", "exactly one input"),
        ("INPUT(a)\nOUTPUT(y)\ny = AND(a)", "at least two inputs"),
        ("INPUT(a)\nOUTPUT(y)\ny = NOT()", "invalid gate input list"),
        ("INPUT(a)\nOUTPUT(y)\ny = NAND(a,)", "invalid gate input list"),
        ("INPUT(a)\nOUTPUT(a)\nnot a statement", "invalid BENCH statement"),
        ("INPUT(a)", "one INPUT and one OUTPUT"),
        ("OUTPUT(y)", "one INPUT and one OUTPUT"),
    ],
)
def test_rejects_invalid_or_unsupported_netlists(text, message):
    with pytest.raises(NetlistError, match=message):
        parse_bench(text, name="invalid")
