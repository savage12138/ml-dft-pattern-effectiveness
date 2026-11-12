"""Deterministic, two-valued, zero-delay fault-free logic simulation."""

from collections.abc import Mapping, Sequence
from numbers import Integral

from dft_effectiveness.netlist import Circuit


# Calculate the binary output of one supported primitive.
def _evaluate_gate(kind: str, values: tuple[int, ...]) -> int:
    # Choose the Boolean operation associated with this gate type.
    match kind:
        # Handle an AND gate, which is one only when every input is one.
        case "AND":
            # Return one if all inputs are one; otherwise return zero.
            return int(all(values))
        # Handle a NAND gate, the inverse of an AND gate.
        case "NAND":
            # Return zero if all inputs are one; otherwise return one.
            return int(not all(values))
        # Handle an OR gate, which is one when at least one input is one.
        case "OR":
            # Return one if at least one input is one; otherwise return zero.
            return int(any(values))
        # Handle a NOR gate, the inverse of an OR gate.
        case "NOR":
            # Return one only when every input is zero.
            return int(not any(values))
        # Handle XOR using odd parity for any supported number of inputs.
        case "XOR":
            # Use the remainder after division by two to test for an odd number of ones.
            return sum(values) % 2
        # Handle XNOR using even parity for any supported number of inputs.
        case "XNOR":
            # Invert odd parity to return one for an even number of ones.
            return 1 - sum(values) % 2
        # Handle inversion of one binary input.
        case "NOT":
            # Subtract the single binary input from one to invert it.
            return 1 - values[0]
        # Handle a buffer that passes its input through unchanged.
        case "BUF":
            # Return the single input value without changing it.
            return values[0]
        # Catch any unsupported primitive that reaches the evaluator.
        case _:
            # Stop with a descriptive error instead of silently accepting invalid data.
            raise ValueError(f"Unsupported gate: {kind}")


# Validate a supplied pattern and return a fresh input-value dictionary.
def _input_values(circuit: Circuit, pattern: Mapping[str, int] | Sequence[int]) -> dict[str, int]:
    """Validate one pattern and build a fresh primary-input value dictionary."""
    # Distinguish named-input dictionaries from positional input sequences.
    if isinstance(pattern, Mapping):
        # Find circuit inputs omitted from the supplied dictionary.
        missing = set(circuit.inputs) - pattern.keys()
        # Find supplied dictionary keys that are not circuit inputs.
        extra = pattern.keys() - set(circuit.inputs)
        # Reject any dictionary that does not name exactly the primary inputs.
        if missing or extra:
            # Stop with a descriptive error instead of silently accepting invalid data.
            raise ValueError(
                # Supply this readable text, inserting calculated values where braces appear.
                f"Input names do not match circuit: missing={sorted(missing)}, "
                # Supply this readable text, inserting calculated values where braces appear.
                f"extra={sorted(extra, key=str)}"
            # Close the function arguments or grouped expression begun above.
            )
        # Arrange dictionary values in the circuit primary-input declaration order.
        bits = tuple(pattern[name] for name in circuit.inputs)
    # Handle the alternative case when the preceding condition did not hold.
    else:
        # Copy the positional input sequence into an immutable tuple.
        bits = tuple(pattern)
        # Require exactly one supplied bit per primary input.
        if len(bits) != len(circuit.inputs):
            # Stop with a descriptive error instead of silently accepting invalid data.
            raise ValueError(f"Expected {len(circuit.inputs)} input bits, received {len(bits)}")

    # Pair each input name with its bit, requiring equal-length sequences.
    for name, bit in zip(circuit.inputs, bits, strict=True):
        # Reject fractions, strings, and integers other than zero or one.
        if not isinstance(bit, Integral) or bit not in (0, 1):
            # Stop with a descriptive error instead of silently accepting invalid data.
            raise ValueError(f"Input {name} must be integral 0 or 1, received {bit!r}")
    # Build a fresh dictionary of input names and plain integer bit values.
    return {name: int(bit) for name, bit in zip(circuit.inputs, bits, strict=True)}


# Evaluate the healthy circuit and return the value of every signal.
def simulate(circuit: Circuit, pattern: Mapping[str, int] | Sequence[int]) -> dict[str, int]:
    """Return every signal's binary value for one fault-free evaluation.

    Construct circuits with read_bench/parse_bench. A positional pattern follows
    circuit.inputs exactly; a mapping must contain exactly those input names.
    Values must be integral 0/1 (booleans are accepted). Each call starts fresh.
    """
    # Validate the pattern and start a fresh dictionary of primary-input values.
    values = _input_values(circuit, pattern)
    # Evaluate gates in the validated order, after their input drivers.
    for gate in circuit.gates:
        # Read this gate's input values, apply its operation, and save its output.
        values[gate.output] = _evaluate_gate(gate.kind, tuple(values[node] for node in gate.inputs))
    # Return all computed signal values, including inputs and internal signals.
    return values
