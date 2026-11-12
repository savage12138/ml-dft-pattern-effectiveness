"""Netlist checks that prevent silent changes to circuit interpretation."""

from collections import Counter
from pathlib import Path

import pytest

from dft_effectiveness import NetlistError, parse_bench, read_bench

# Find the repository root by moving two levels up from this file.
ROOT = Path(__file__).resolve().parents[1]


# Check that c17 ports and gates.
def test_c17_ports_and_gates():
    # Load or construct the circuit used by the following simulation or check.
    circuit = read_bench(ROOT / "data/raw/c17.bench")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert circuit.inputs == ("1", "2", "3", "6", "7")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert circuit.outputs == ("22", "23")
    # Require the expected count; a different value makes this correctness check fail.
    assert len(circuit.signals) == 11
    # Require this result to match the stated expectation; otherwise fail the check.
    assert Counter(gate.kind for gate in circuit.gates) == {"NAND": 6}


# Check that c432 uses definitions not inaccurate header.
def test_c432_uses_definitions_not_inaccurate_header():
    # Load or construct the circuit used by the following simulation or check.
    circuit = read_bench(ROOT / "data/raw/c432.bench")
    # Require the expected count; a different value makes this correctness check fail.
    assert (len(circuit.inputs), len(circuit.outputs), len(circuit.gates)) == (36, 7, 160)
    # Require the expected count; a different value makes this correctness check fail.
    assert len(circuit.signals) == 196
    # Require this result to match the stated expectation; otherwise fail the check.
    assert Counter(gate.kind for gate in circuit.gates) == {
        # Record the independently counted number of inverter gates.
        "NOT": 40,
        # Record the independently counted number of NAND gates.
        "NAND": 79,
        # Record the independently counted number of NOR gates.
        "NOR": 19,
        # Record the independently counted number of AND gates.
        "AND": 4,
        # Record the independently counted number of XOR gates.
        "XOR": 18,
    # Finish the named collection of fields begun above.
    }


# Check that comments whitespace forward references and port order.
def test_comments_whitespace_forward_references_and_port_order():
    # Load or construct the circuit used by the following simulation or check.
    circuit = parse_bench(
        """# Deliberately list output gate before its dependency.
        INPUT(b)
        INPUT(a) # positional order must remain b, a
        OUTPUT(y)
        OUTPUT(z)
        y = nand(z, b)
        z = BUFF( a )
        """
    # Close the function arguments or grouped expression begun above.
    )
    # Require this result to match the stated expectation; otherwise fail the check.
    assert circuit.inputs == ("b", "a")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert circuit.outputs == ("y", "z")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert tuple(gate.output for gate in circuit.gates) == ("z", "y")
    # Require this result to match the stated expectation; otherwise fail the check.
    assert circuit.gates[0].kind == "BUF"


# Run this test repeatedly with each input and expected-result pair below.
@pytest.mark.parametrize(
    # Supply the next value or argument in the operation begun above.
    ("text", "message"),
    # Begin an ordered list of the entries below.
    [
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nINPUT(a)\nOUTPUT(a)", "duplicate INPUT"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(a)\nOUTPUT(a)", "duplicate OUTPUT"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(a)\na = NOT(a)", "multiple drivers"),
        # Provide this gate type and its independently specified expected truth-table outputs.
        ("a = NOT(b)\nINPUT(a)\nINPUT(b)\nOUTPUT(a)", "multiple drivers"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(a)\ny = BUF(a)", "multiple drivers"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = AND(a, absent)", "undefined signals"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(absent)", "undefined outputs"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(z)\nz = NOT(y)", "combinational cycle"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(y)", "combinational cycle"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = DFF(a)", "unsupported gate DFF"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = NOT(a, a)", "exactly one input"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = AND(a)", "at least two inputs"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = NOT()", "invalid gate input list"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(y)\ny = NAND(a,)", "invalid gate input list"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)\nOUTPUT(a)\nnot a statement", "invalid BENCH statement"),
        # Provide an invalid circuit example together with the error it must trigger.
        ("INPUT(a)", "one INPUT and one OUTPUT"),
        # Supply the next value or argument in the operation begun above.
        ("OUTPUT(y)", "one INPUT and one OUTPUT"),
    # Finish the ordered collection of entries begun above.
    ],
# Close the function arguments or grouped expression begun above.
)
# Check that rejects invalid or unsupported netlists.
def test_rejects_invalid_or_unsupported_netlists(text, message):
    # Expect the enclosed invalid operation to raise the specified error.
    with pytest.raises(NetlistError, match=message):
        # Run the operation being checked with the specified input data.
        parse_bench(text, name="invalid")
