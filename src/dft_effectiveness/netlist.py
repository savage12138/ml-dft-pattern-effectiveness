"""Read the combinational BENCH subset used by the project's ISCAS-85 files."""

import re
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Never


class NetlistError(ValueError):
    """The netlist is malformed or outside the supported combinational subset."""


@dataclass(frozen=True)
class Gate:
    output: str
    kind: str
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class Circuit:
    """A validated circuit returned by parse_bench or read_bench.

    Input/output tuples retain declaration order. Gates are in dependency order.
    Signal names are strings, including names that look like numbers.
    """

    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    gates: tuple[Gate, ...]

    @property
    def signals(self) -> tuple[str, ...]:
        """Primary inputs followed by each gate output, without duplicates."""
        return self.inputs + tuple(gate.output for gate in self.gates)


_SIGNAL = r"[A-Za-z0-9_.$\[\]]+"
_PORT = re.compile(rf"(INPUT|OUTPUT)\s*\(\s*({_SIGNAL})\s*\)", re.IGNORECASE)
_GATE = re.compile(rf"({_SIGNAL})\s*=\s*([A-Za-z][A-Za-z0-9_]*)\s*\((.*?)\)")
_UNARY = {"NOT", "BUF"}
_MULTI = {"AND", "NAND", "OR", "NOR", "XOR", "XNOR"}


def parse_bench(text: str, *, name: str = "circuit") -> Circuit:
    """Parse a combinational circuit, rejecting ambiguous or invalid wiring.

    Supported primitives: AND, NAND, OR, NOR, XOR, XNOR, NOT, BUF, and BUFF
    (an alias for BUF). Multi-input XOR/XNOR use parity semantics. Sequential
    elements, constants, unknown values, and timing annotations are unsupported.
    Blank lines and full-line/inline # comments are ignored.
    """
    inputs: list[str] = []
    outputs: list[str] = []
    input_names: set[str] = set()
    output_names: set[str] = set()
    gates: dict[str, Gate] = {}

    def fail(line_number: int, message: str) -> Never:
        raise NetlistError(f"{name}:{line_number}: {message}")

    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        if match := _PORT.fullmatch(line):
            kind, signal = match.groups()
            if kind.upper() == "INPUT":
                if signal in input_names:
                    fail(line_number, f"duplicate INPUT({signal})")
                if signal in gates:
                    fail(line_number, f"multiple drivers for {signal}: input and gate")
                inputs.append(signal)
                input_names.add(signal)
            else:
                if signal in output_names:
                    fail(line_number, f"duplicate OUTPUT({signal})")
                outputs.append(signal)
                output_names.add(signal)
            continue

        match = _GATE.fullmatch(line)
        if match is None:
            fail(line_number, f"invalid BENCH statement: {line}")
        signal, kind, arguments = match.groups()
        kind = kind.upper()
        if kind == "BUFF":
            kind = "BUF"
        if kind not in _UNARY | _MULTI:
            fail(
                line_number,
                f"unsupported gate {kind}; only combinational Boolean gates are supported",
            )
        if signal in input_names or signal in gates:
            fail(line_number, f"multiple drivers for {signal}")
        fanins = tuple(argument.strip() for argument in arguments.split(","))
        if not all(re.fullmatch(_SIGNAL, argument) for argument in fanins):
            fail(line_number, f"invalid gate input list for {signal}")
        if kind in _UNARY and len(fanins) != 1:
            fail(line_number, f"{kind} requires exactly one input")
        if kind in _MULTI and len(fanins) < 2:
            fail(line_number, f"{kind} requires at least two inputs")
        gates[signal] = Gate(output=signal, kind=kind, inputs=fanins)

    if not inputs or not outputs:
        raise NetlistError(f"{name}: at least one INPUT and one OUTPUT are required")
    drivers = input_names | gates.keys()
    for gate in gates.values():
        missing = set(gate.inputs) - drivers
        if missing:
            raise NetlistError(
                f"{name}: gate {gate.output} uses undefined signals: {', '.join(sorted(missing))}"
            )
    missing_outputs = output_names - drivers
    if missing_outputs:
        raise NetlistError(f"{name}: undefined outputs: {', '.join(sorted(missing_outputs))}")

    dependencies = {signal: () for signal in inputs}
    dependencies.update({gate.output: gate.inputs for gate in gates.values()})
    try:
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        cycle = " -> ".join(exc.args[1])
        raise NetlistError(f"{name}: combinational cycle: {cycle}") from exc

    return Circuit(
        name=name,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        gates=tuple(gates[signal] for signal in order if signal in gates),
    )


def read_bench(path: str | Path) -> Circuit:
    """Load a BENCH file without changing its contents."""
    path = Path(path)
    return parse_bench(path.read_text(encoding="utf-8"), name=path.stem)
