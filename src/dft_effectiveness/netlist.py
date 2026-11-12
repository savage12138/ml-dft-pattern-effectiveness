"""Read the combinational BENCH subset used by the project's ISCAS-85 files."""

import re
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Never


# Define a specific error type for malformed or unsupported circuit descriptions.
class NetlistError(ValueError):
    """The netlist is malformed or outside the supported combinational subset."""


# Let Python create an immutable record whose fields cannot be reassigned.
@dataclass(frozen=True)
# Describe one logic gate by its output name, primitive type, and input names.
class Gate:
    # Store the name of the signal driven by this gate as text.
    output: str
    # Store the gate type, such as NAND or XOR, as text.
    kind: str
    # Store ordered input names in a tuple, an immutable sequence.
    inputs: tuple[str, ...]


# Let Python create an immutable record whose fields cannot be reassigned.
@dataclass(frozen=True)
# Group the circuit name, ordered ports, and dependency-ordered gates into one record.
class Circuit:
    """A validated circuit returned by parse_bench or read_bench.

    Input/output tuples retain declaration order. Gates are in dependency order.
    Signal names are strings, including names that look like numbers.
    """

    # Store a readable circuit name for reports and error messages.
    name: str
    # Store ordered input names in a tuple, an immutable sequence.
    inputs: tuple[str, ...]
    # Store primary-output names in their original declaration order.
    outputs: tuple[str, ...]
    # Store gates in an order that evaluates each driver before its receivers.
    gates: tuple[Gate, ...]

    # Allow callers to read this calculated value like an ordinary attribute.
    @property
    # List the primary inputs and all gate outputs that make up the circuit signals.
    def signals(self) -> tuple[str, ...]:
        """Primary inputs followed by each gate output, without duplicates."""
        # Combine primary-input names with every gate-output name, preserving their order.
        return self.inputs + tuple(gate.output for gate in self.gates)


# Define the characters allowed in BENCH signal names, including numeric names.
_SIGNAL = r"[A-Za-z0-9_.$\[\]]+"
# Compile a reusable text pattern for INPUT and OUTPUT declarations.
_PORT = re.compile(rf"(INPUT|OUTPUT)\s*\(\s*({_SIGNAL})\s*\)", re.IGNORECASE)
# Compile a text pattern that extracts a gate output, type, and input list.
_GATE = re.compile(rf"({_SIGNAL})\s*=\s*([A-Za-z][A-Za-z0-9_]*)\s*\((.*?)\)")
# List primitives that must receive exactly one input.
_UNARY = {"NOT", "BUF"}
# List primitives that must receive at least two inputs.
_MULTI = {"AND", "NAND", "OR", "NOR", "XOR", "XNOR"}


# Read BENCH text and reject invalid circuit wiring or unsupported constructs.
def parse_bench(text: str, *, name: str = "circuit") -> Circuit:
    """Parse a combinational circuit, rejecting ambiguous or invalid wiring.

    Supported primitives: AND, NAND, OR, NOR, XOR, XNOR, NOT, BUF, and BUFF
    (an alias for BUF). Multi-input XOR/XNOR use parity semantics. Sequential
    elements, constants, unknown values, and timing annotations are unsupported.
    Blank lines and full-line/inline # comments are ignored.
    """
    # Start an empty ordered list of primary-input names.
    inputs: list[str] = []
    # Start an empty ordered list of primary-output names.
    outputs: list[str] = []
    # Track unique input names in a set for fast duplicate checks.
    input_names: set[str] = set()
    # Track unique output names separately from their declaration order.
    output_names: set[str] = set()
    # Map each driven signal name to the gate that drives it.
    gates: dict[str, Gate] = {}

    # Define a helper that always stops parsing with a source-line error.
    def fail(line_number: int, message: str) -> Never:
        # Report the circuit name, source line, and reason parsing failed.
        raise NetlistError(f"{name}:{line_number}: {message}")

    # Read source lines while numbering them from one for human-readable errors.
    for line_number, raw in enumerate(text.splitlines(), start=1):
        # Remove any comment and surrounding spaces before parsing the statement.
        line = raw.split("#", 1)[0].strip()
        # Recognize blank lines and lines that contained only a comment.
        if not line:
            # Skip the rest of this loop iteration and move to the next item.
            continue

        # Check for a complete port declaration and save the matching fields.
        if match := _PORT.fullmatch(line):
            # Unpack the declaration type and signal name from the matched text.
            kind, signal = match.groups()
            # Handle input declarations without depending on letter case.
            if kind.upper() == "INPUT":
                # Detect an input name that was already declared.
                if signal in input_names:
                    # Report this invalid circuit statement with its source line number.
                    fail(line_number, f"duplicate INPUT({signal})")
                # Check whether another gate already drives the proposed input signal.
                if signal in gates:
                    # Report this invalid circuit statement with its source line number.
                    fail(line_number, f"multiple drivers for {signal}: input and gate")
                # Append this input name so positional patterns follow declaration order.
                inputs.append(signal)
                # Remember this input name for later uniqueness and wiring checks.
                input_names.add(signal)
            # Handle the alternative case when the preceding condition did not hold.
            else:
                # Check whether this output port was already declared.
                if signal in output_names:
                    # Report this invalid circuit statement with its source line number.
                    fail(line_number, f"duplicate OUTPUT({signal})")
                # Append this output name in its original declaration order.
                outputs.append(signal)
                # Remember that this output name has already appeared.
                output_names.add(signal)
            # Skip the rest of this loop iteration and move to the next item.
            continue

        # Try reading the entire remaining statement as a gate definition.
        match = _GATE.fullmatch(line)
        # Detect text that does not match a supported gate definition.
        if match is None:
            # Report this invalid circuit statement with its source line number.
            fail(line_number, f"invalid BENCH statement: {line}")
        # Unpack the output signal, primitive name, and comma-separated inputs.
        signal, kind, arguments = match.groups()
        # Normalize primitive names so different letter cases behave identically.
        kind = kind.upper()
        # Recognize the alternate BENCH spelling for a buffer.
        if kind == "BUFF":
            # Use one standard buffer name throughout the simulator.
            kind = "BUF"
        # Reject primitive names outside the union of supported gate types.
        if kind not in _UNARY | _MULTI:
            # Report this invalid circuit statement with its source line number.
            fail(
                # Use this current value in the surrounding expression.
                line_number,
                # Supply this readable text, inserting calculated values where braces appear.
                f"unsupported gate {kind}; only combinational Boolean gates are supported",
            # Close the function arguments or grouped expression begun above.
            )
        # Ensure this signal is not already driven by an input or another gate.
        if signal in input_names or signal in gates:
            # Report this invalid circuit statement with its source line number.
            fail(line_number, f"multiple drivers for {signal}")
        # Split input names on commas, remove spaces, and preserve pin order.
        fanins = tuple(argument.strip() for argument in arguments.split(","))
        # Require every gate input to be a valid, nonempty signal name.
        if not all(re.fullmatch(_SIGNAL, argument) for argument in fanins):
            # Report this invalid circuit statement with its source line number.
            fail(line_number, f"invalid gate input list for {signal}")
        # Check that an inverter or buffer receives exactly one input.
        if kind in _UNARY and len(fanins) != 1:
            # Report this invalid circuit statement with its source line number.
            fail(line_number, f"{kind} requires exactly one input")
        # Check that a multi-input primitive receives at least two inputs.
        if kind in _MULTI and len(fanins) < 2:
            # Report this invalid circuit statement with its source line number.
            fail(line_number, f"{kind} requires at least two inputs")
        # Save the validated gate under the name of the signal it drives.
        gates[signal] = Gate(output=signal, kind=kind, inputs=fanins)

    # Require at least one primary input and one primary output.
    if not inputs or not outputs:
        # Stop with a descriptive error instead of silently accepting invalid data.
        raise NetlistError(f"{name}: at least one INPUT and one OUTPUT are required")
    # Collect all signal names that have a primary-input or gate driver.
    drivers = input_names | gates.keys()
    # Inspect every parsed gate for references to missing drivers.
    for gate in gates.values():
        # Find input names used by this gate that no input or gate drives.
        missing = set(gate.inputs) - drivers
        # Detect unresolved references before attempting simulation.
        if missing:
            # Stop with a descriptive error instead of silently accepting invalid data.
            raise NetlistError(
                # Supply this readable text, inserting calculated values where braces appear.
                f"{name}: gate {gate.output} uses undefined signals: {', '.join(sorted(missing))}"
            # Close the function arguments or grouped expression begun above.
            )
    # Find output ports whose signals have no driver.
    missing_outputs = output_names - drivers
    # Reject output ports that cannot be assigned a Boolean value.
    if missing_outputs:
        # Stop with a descriptive error instead of silently accepting invalid data.
        raise NetlistError(f"{name}: undefined outputs: {', '.join(sorted(missing_outputs))}")

    # Declare that primary inputs have no earlier gate dependencies.
    dependencies = {signal: () for signal in inputs}
    # Record the signals that must be evaluated before each gate output.
    dependencies.update({gate.output: gate.inputs for gate in gates.values()})
    # Attempt the following operation while allowing the specific error handler below.
    try:
        # Order signals so every gate follows all of its input drivers.
        order = tuple(TopologicalSorter(dependencies).static_order())
    # Handle a feedback loop, which is invalid in this combinational model.
    except CycleError as exc:
        # Turn the detected feedback path into a readable chain of signal names.
        cycle = " -> ".join(exc.args[1])
        # Stop with a descriptive error instead of silently accepting invalid data.
        raise NetlistError(f"{name}: combinational cycle: {cycle}") from exc

    # Return one validated, immutable circuit description.
    return Circuit(
        # Attach the circuit name used in reports and errors.
        name=name,
        # Freeze primary-input order so positional vectors remain unambiguous.
        inputs=tuple(inputs),
        # Freeze primary-output order so output comparisons remain consistent.
        outputs=tuple(outputs),
        # Keep only gates, arranged in the dependency order computed above.
        gates=tuple(gates[signal] for signal in order if signal in gates),
    # Close the function arguments or grouped expression begun above.
    )


# Read a BENCH file while leaving its original bytes unchanged.
def read_bench(path: str | Path) -> Circuit:
    """Load a BENCH file without changing its contents."""
    # Convert the supplied filename into a Python filesystem-path object.
    path = Path(path)
    # Read the source text and parse it using the filename as the circuit name.
    return parse_bench(path.read_text(encoding="utf-8"), name=path.stem)
