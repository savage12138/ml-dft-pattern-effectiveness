"""Deductive correctness at reconvergent paths, repeated pins, and output branches."""

import random
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import dft_effectiveness.faults as fault_module
from dft_effectiveness import (
    Fault,
    deductive_output_faults,
    detect_faults,
    detect_faults_serial,
    fault_universe,
    parse_bench,
    read_bench,
    simulate,
    simulate_fault,
)

# Find the checked-in benchmarks and synthetic fixtures relative to this test file.
ROOT = Path(__file__).resolve().parents[1]


# Check all inputs of both small fixtures against explicit per-fault output simulation.
@pytest.mark.parametrize("path", ["data/raw/c17.bench", "tests/fixtures/gates_and_branches.bench"])
# Compare per-output fault identities, which is stronger than comparing only detection counts.
def test_each_output_list_matches_serial_for_every_small_fixture_pattern(path):
    # Read the circuit whose entire binary input space is small enough to enumerate.
    circuit = read_bench(ROOT / path)
    # Visit every possible pattern without sampling or filtering it.
    for bits in product((0, 1), repeat=len(circuit.inputs)):
        # Obtain healthy values to decide which individually faulty outputs changed.
        healthy = simulate(circuit, bits)
        # Compute the new algorithm's lists once for the complete fault universe.
        lists = deductive_output_faults(circuit, bits)
        # Preserve primary-output order in the public result.
        assert tuple(lists) == circuit.outputs
        # Reconstruct independent expected lists using single-fault circuit evaluations.
        expected = {signal: set() for signal in circuit.outputs}
        # Test every stem and branch fault, including those not activated by the current pattern.
        for fault in fault_universe(circuit):
            # Explicitly simulate just this fault using the retained serial evaluator.
            faulty = simulate_fault(circuit, bits, fault)
            # Inspect each output separately instead of combining detections too early.
            for signal, value in zip(circuit.outputs, faulty, strict=True):
                # A changed output must contain this fault in its deductive list.
                if value != healthy[signal]:
                    # Retain the exact identity of the fault responsible for the change.
                    expected[signal].add(fault)
        # Require exact agreement at every observed output for this input pattern.
        assert lists == expected
        # Require the default API to return precisely the union of all observed lists.
        assert detect_faults(circuit, bits) == set().union(*expected.values())


# Exercise both controlling values and both inverted and noninverted gate outputs.
@pytest.mark.parametrize("kind", ["AND", "NAND", "OR", "NOR"])
# Ensure the same fault can propagate through multiple controlling pins together.
def test_shared_fault_must_flip_all_controlling_inputs(kind):
    # Two separate buffers reconverge at one gate while sharing the same upstream stem.
    circuit = parse_bench(f"INPUT(a)\nOUTPUT(y)\np = BUF(a)\nq = BUF(a)\ny = {kind}(p,q)")
    # Check both activation polarities, including each gate family's controlling case.
    for bit in (0, 1):
        # A shared stem fault flips both equal-valued inputs, so the output must change.
        assert Fault("stem:a", 1 - bit) in detect_faults(circuit, [bit])
        # Require the complete set to match explicit faulty evaluation too.
        assert detect_faults(circuit, [bit]) == detect_faults_serial(circuit, [bit])


# Test subtraction of faults that would also flip a noncontrolling input.
@pytest.mark.parametrize("kind", ["AND", "NAND", "OR", "NOR"])
# Opposite-valued reconvergent paths must block an ancestor fault at this output.
def test_mixed_controlling_inputs_block_shared_fault(kind):
    # The two gate inputs remain complementary even if their shared source is flipped.
    circuit = parse_bench(f"INPUT(a)\nOUTPUT(y)\np = BUF(a)\nq = NOT(a)\ny = {kind}(p,q)")
    # Evaluate both healthy input values so the controlling pin changes sides.
    for bit in (0, 1):
        # Flipping both complementary paths leaves AND/OR and NAND/NOR outputs unchanged.
        assert Fault("stem:a", 1 - bit) not in detect_faults(circuit, [bit])
        # Check every other modeled fault as well, including separate branch faults.
        assert detect_faults(circuit, [bit]) == detect_faults_serial(circuit, [bit])


# Test odd and even multiplicities for both parity primitives.
@pytest.mark.parametrize("kind", ["XOR", "XNOR"])
# Include more than two pins so cancellation is checked for multi-input gates too.
@pytest.mark.parametrize("count", [2, 3, 4])
# Shared faults cancel on even counts while local branch faults still affect one pin.
def test_parity_uses_symmetric_difference_for_repeated_pins(kind, count):
    # Connect the same source to every input of this parity gate.
    arguments = ",".join(["a"] * count)
    # Parse the deliberately repeated-pin circuit through the normal validated loader.
    circuit = parse_bench(f"INPUT(a)\nOUTPUT(y)\ny = {kind}({arguments})")
    # Test faults activated by either healthy value of the shared primary input.
    for bit in (0, 1):
        # Compute the complete detection set using deductive propagation.
        detected = detect_faults(circuit, [bit])
        # Only an odd number of simultaneous input flips changes parity.
        assert (Fault("stem:a", 1 - bit) in detected) == (count % 2 == 1)
        # A pin fault affects just one receiver even when the original signal is repeated.
        for pin in range(count):
            # Every activated individual branch fault must therefore be detectable.
            assert Fault(f"pin:y:{pin}", 1 - bit) in detected
        # Require complete agreement with the serial reference.
        assert detected == detect_faults_serial(circuit, [bit])


# Verify output branches are observation-only even when their stem also feeds a gate.
def test_output_port_and_gate_pin_faults_are_isolated():
    # Observe input a directly while also passing it through an inverter.
    circuit = parse_bench("INPUT(a)\nOUTPUT(a)\nOUTPUT(y)\ny = NOT(a)")
    # Evaluate the per-output lists for a healthy input value of zero.
    lists = deductive_output_faults(circuit, [0])
    # The output-port branch changes only direct observation of a.
    assert Fault("output:a", 1) in lists["a"] and Fault("output:a", 1) not in lists["y"]
    # The inverter's input branch changes only y, never direct observation of a.
    assert Fault("pin:y:0", 1) in lists["y"] and Fault("pin:y:0", 1) not in lists["a"]
    # The shared stem affects both receivers.
    assert Fault("stem:a", 1) in lists["a"] & lists["y"]
    # Returned sets are immutable and independent of later calls.
    assert all(isinstance(faults, frozenset) for faults in lists.values())


# Check reproducible mixed-gate circuits beyond the fixed benchmark layouts.
@pytest.mark.parametrize("seed", range(8))
# Generate small acyclic circuits with reconvergence and compare their complete label sets.
def test_seeded_acyclic_circuits_match_serial_exhaustively(seed):
    # Keep circuit generation separate from every other random operation in the test suite.
    rng = random.Random(seed)
    # Start with three primary inputs whose eight combinations can all be checked.
    signals = ["a", "b", "c"]
    # Declare the inputs before defining the synthetic gate network.
    lines = [f"INPUT({signal})" for signal in signals]
    # Exercise every supported family in every generated circuit.
    kinds = ("AND", "NAND", "OR", "NOR", "XOR", "XNOR", "NOT", "BUF")
    # Build sixteen gates so there are opportunities for multiple reconvergent paths.
    for index in range(16):
        # Cycle through primitive types so each appears at least twice.
        kind = kinds[index % len(kinds)]
        # Choose one pin for unary gates and two to four pins for other gates.
        count = 1 if kind in ("NOT", "BUF") else rng.randrange(2, 5)
        # Sample from existing signals with replacement to include repeated fanins.
        inputs = ",".join(rng.choices(signals, k=count))
        # Assign a unique name to the next gate's output.
        output = f"g{index}"
        # Add a gate whose inputs can refer only to earlier drivers, ensuring an acyclic graph.
        lines.append(f"{output} = {kind}({inputs})")
        # Allow later gates to reuse this output, creating fanout and reconvergence.
        signals.append(output)
    # Include an observed primary input and intermediate signal to exercise output branches.
    lines.extend(f"OUTPUT({signal})" for signal in ("a", "g3", "g14", "g15"))
    # Let the production loader check the generated description before simulation.
    circuit = parse_bench("\n".join(lines))
    # Exhaust every primary-input pattern on this complete synthetic circuit.
    for bits in product((0, 1), repeat=3):
        # Require equality of fault identities, not merely total detection counts.
        assert detect_faults(circuit, bits) == detect_faults_serial(circuit, bits)


# Verify the default detector cannot silently fall back to per-fault simulation.
def test_default_detector_does_not_call_serial_evaluator(monkeypatch):
    # Use a buffer whose full detection set is obvious without another simulator.
    circuit = parse_bench("INPUT(a)\nOUTPUT(y)\ny = BUF(a)")

    # Replace the serial core with a function that fails if called.
    def forbidden(*args, **kwargs):
        # A serial evaluation here would violate the requested default algorithm.
        raise AssertionError("Deductive labeling must not call the serial fault evaluator.")

    # Patch the exact low-level function used to evaluate one explicitly injected fault.
    monkeypatch.setattr(fault_module, "_fault_outputs", forbidden)
    # Require successful labeling using only healthy simulation and fault-set propagation.
    assert detect_faults(circuit, [0]) == {Fault("stem:a", 1), Fault("stem:y", 1)}


# Preserve support for dictionaries, NumPy integers, and gate-free circuits.
def test_input_forms_and_direct_primary_outputs():
    # A direct output has only an input stem; the unused input must not appear in detections.
    circuit = parse_bench("INPUT(a)\nINPUT(unused)\nOUTPUT(a)")
    # Declare the exact expected set for input a equal to zero.
    expected = {Fault("stem:a", 1)}
    # Positional and named input formats must produce the same full set.
    assert detect_faults(circuit, [0, 1]) == expected
    # Named inputs are allowed in any dictionary insertion order.
    assert detect_faults(circuit, {"unused": 1, "a": 0}) == expected
    # Binary NumPy integer vectors retain the existing input-validation contract.
    assert detect_faults(circuit, np.array([0, 1], dtype=np.uint8)) == expected
