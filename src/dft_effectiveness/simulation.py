"""Deterministic, two-valued, zero-delay fault-free logic simulation."""

from collections.abc import Mapping, Sequence
from numbers import Integral

from dft_effectiveness.netlist import Circuit


def _evaluate_gate(kind: str, values: tuple[int, ...]) -> int:
    match kind:
        case "AND":
            return int(all(values))
        case "NAND":
            return int(not all(values))
        case "OR":
            return int(any(values))
        case "NOR":
            return int(not any(values))
        case "XOR":
            return sum(values) % 2
        case "XNOR":
            return 1 - sum(values) % 2
        case "NOT":
            return 1 - values[0]
        case "BUF":
            return values[0]
        case _:
            raise ValueError(f"Unsupported gate: {kind}")


def simulate(circuit: Circuit, pattern: Mapping[str, int] | Sequence[int]) -> dict[str, int]:
    """Return the binary value of every signal for one fault-free evaluation.

    Construct circuits with read_bench/parse_bench. A positional pattern follows
    circuit.inputs exactly. A mapping must contain exactly the primary-input
    names. Values must be integral 0/1 (booleans are accepted). Each call starts
    with a fresh signal map; there is no previous-pattern state or fault injection.
    """
    if isinstance(pattern, Mapping):
        missing = set(circuit.inputs) - pattern.keys()
        extra = pattern.keys() - set(circuit.inputs)
        if missing or extra:
            raise ValueError(
                f"Input names do not match circuit: missing={sorted(missing)}, "
                f"extra={sorted(extra, key=str)}"
            )
        bits = tuple(pattern[name] for name in circuit.inputs)
    else:
        bits = tuple(pattern)
        if len(bits) != len(circuit.inputs):
            raise ValueError(f"Expected {len(circuit.inputs)} input bits, received {len(bits)}")

    for name, bit in zip(circuit.inputs, bits, strict=True):
        if not isinstance(bit, Integral) or bit not in (0, 1):
            raise ValueError(f"Input {name} must be integral 0 or 1, received {bit!r}")
    values = {name: int(bit) for name, bit in zip(circuit.inputs, bits, strict=True)}
    for gate in circuit.gates:
        values[gate.output] = _evaluate_gate(gate.kind, tuple(values[node] for node in gate.inputs))
    return values
