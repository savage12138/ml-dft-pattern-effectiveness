"""Complete single stuck-at detection under docs/fault-model.md, version 1."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

from dft_effectiveness.netlist import Circuit
from dft_effectiveness.simulation import _evaluate_gate, _input_values, simulate


# Store one immutable fault so it can be safely used in a set of detections.
@dataclass(frozen=True)
# Represent one named location permanently forced to either zero or one.
class Fault:
    # Identify a stem, gate-input pin, or output-port branch using the documented format.
    site: str
    # Store the binary value that replaces the healthy value at that location.
    stuck_at: int

    # Check fault values immediately when a caller creates a fault.
    def __post_init__(self) -> None:
        # Reject non-text site names before they can reach the simulator.
        if not isinstance(self.site, str):
            # Tell the caller how fault sites must be represented.
            raise TypeError("Fault site must be a string.")
        # Accept integral binary values, following the pattern-input convention.
        if not isinstance(self.stuck_at, Integral) or self.stuck_at not in (0, 1):
            # Reject fractional values and values other than zero or one.
            raise ValueError("A stuck-at value must be integral 0 or 1.")

    # Expose a readable attribute without requiring callers to invoke a method.
    @property
    # Build the permanent identifier written into generated datasets.
    def id(self) -> str:
        # Include both the physical location and forced value in the identifier.
        return f"{self.site}/sa{int(self.stuck_at)}"


# Enumerate every fault without removing equivalents or previously detected faults.
@lru_cache(maxsize=32)
# Reuse immutable universes for repeated evaluations of the same immutable circuit.
def fault_universe(circuit: Circuit) -> tuple[Fault, ...]:
    # Count each receiving pin separately, even when two pins share the same signal.
    receivers = Counter(signal for gate in circuit.gates for signal in gate.inputs)
    # Count a primary-output port as another receiver of its driving signal.
    receivers.update(circuit.outputs)
    # Add one stem location for every primary input and gate output.
    sites = [f"stem:{signal}" for signal in circuit.signals]
    # Visit gates in dependency order to make the enumeration reproducible.
    for gate in circuit.gates:
        # Give each gate input its own zero-based pin number.
        for pin, signal in enumerate(gate.inputs):
            # Separate branch faults are needed only where a signal has multiple receivers.
            if receivers[signal] > 1:
                # Name the receiving gate and pin, rather than only the shared source.
                sites.append(f"pin:{gate.output}:{pin}")
    # Visit output ports in their original declaration order.
    for signal in circuit.outputs:
        # An output port can be a separate branch when its signal also feeds a gate.
        if receivers[signal] > 1:
            # Keep output-port branch faults separate from the driving stem fault.
            sites.append(f"output:{signal}")
    # Expand each location into its two possible stuck-at faults.
    return tuple(Fault(site, bit) for site in sites for bit in (0, 1))


# Evaluate one already-validated fault without repeating public API checks.
def _fault_outputs(circuit: Circuit, inputs: dict[str, int], fault: Fault) -> tuple[int, ...]:
    # Copy the input values so one fault cannot affect another simulation.
    values = inputs.copy()
    # Split the site identifier into its kind, target, and optional gate-pin number.
    parts = fault.site.split(":")
    # Read whether this is a stem, gate-input branch, or output-port branch.
    kind = parts[0]
    # Read the target signal or receiving gate output name.
    target = parts[1]
    # Convert the forced value to a plain Python integer.
    forced = int(fault.stuck_at)
    # Primary-input stem faults must be applied before any gates are evaluated.
    if kind == "stem" and target in values:
        # Replace the selected primary input for all of its receivers.
        values[target] = forced
    # Evaluate gates only after all their driving signals are available.
    for gate in circuit.gates:
        # Collect the values normally seen at this gate's input pins.
        arguments = [values[signal] for signal in gate.inputs]
        # A branch fault changes only the named receiver, not the source signal.
        if kind == "pin" and gate.output == target:
            # Force the selected pin while leaving the other pins unchanged.
            arguments[int(parts[2])] = forced
        # Calculate the output from this gate's possibly faulty inputs.
        result = _evaluate_gate(gate.kind, tuple(arguments))
        # A gate-output stem fault replaces the gate's calculated result.
        if kind == "stem" and gate.output == target:
            # All later receivers will see this forced output value.
            result = forced
        # Save the result for gates farther along the circuit.
        values[gate.output] = result
    # Start with the values arriving at the primary outputs, in declaration order.
    outputs = [values[signal] for signal in circuit.outputs]
    # A primary-output branch fault affects observation only, not internal gates.
    if kind == "output":
        # Replace only the value at the selected output port.
        outputs[circuit.outputs.index(target)] = forced
    # Return an immutable output vector suitable for comparison with the healthy one.
    return tuple(outputs)


# Simulate one fault and return primary outputs in their declared order.
def simulate_fault(
    # Load or construct the circuit used by the following simulation or check.
    circuit: Circuit, pattern: Mapping[str, int] | Sequence[int], fault: Fault
# Close the function arguments or grouped expression begun above.
) -> tuple[int, ...]:
    # Reject nonexistent sites, including branches on signals with only one receiver.
    if fault not in fault_universe(circuit):
        # Prevent silently treating an invalid fault as an undetected fault.
        raise ValueError(f"Fault does not belong to this circuit's universe: {fault!r}")
    # Validate the pattern using the same rules as fault-free simulation.
    inputs = _input_values(circuit, pattern)
    # Evaluate the circuit with exactly the requested fault.
    return _fault_outputs(circuit, inputs, fault)


# Find every fault detected by one pattern, independently of all other patterns.
def detect_faults(circuit: Circuit, pattern: Mapping[str, int] | Sequence[int]) -> frozenset[Fault]:
    # Validate and copy the primary inputs once for this pattern.
    inputs = _input_values(circuit, pattern)
    # Compute the healthy signal values for the same pattern.
    healthy = simulate(circuit, inputs)
    # Observe only primary outputs when deciding whether a fault is detected.
    expected = tuple(healthy[signal] for signal in circuit.outputs)
    # Start a new detection set for every pattern; never reuse cross-pattern state.
    detected = set()
    # Test the entire declared universe even if earlier patterns detected these faults.
    for fault in fault_universe(circuit):
        # Any changed primary output is sufficient to detect the injected fault.
        if _fault_outputs(circuit, inputs, fault) != expected:
            # Keep the actual fault identity, not just a detection count.
            detected.add(fault)
    # Return a set that callers cannot accidentally modify in place.
    return frozenset(detected)
