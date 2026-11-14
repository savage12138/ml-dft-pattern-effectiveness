"""Deductive single stuck-at detection, with a serial simulator retained as a reference."""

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
    circuit: Circuit,
    # Prepare the input bit pattern or pattern collection for this calculation.
    pattern: Mapping[str, int] | Sequence[int],
    # Store fault for use in the following steps.
    fault: Fault,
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


# Keep the original per-fault circuit simulation as a correctness and timing reference.
def detect_faults_serial(
    # Load or construct the circuit used by the following simulation or check.
    circuit: Circuit, pattern: Mapping[str, int] | Sequence[int]
# Close the function arguments or grouped expression begun above.
) -> frozenset[Fault]:
    """Return the complete detection set by explicitly simulating each individual fault."""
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


# Deduce which upstream faults flip one gate's output from its healthy value.
def _propagate_faults(kind: str, bits: tuple[int, ...], lists: list[set[Fault]]) -> set[Fault]:
    # Inverting a signal changes its healthy value but preserves which faults flip it.
    if kind in ("NOT", "BUF"):
        # Copy the input list so adding a local output fault cannot modify an upstream list.
        return lists[0].copy()
    # Parity changes only when an odd number of a fault's input effects reach this gate.
    if kind in ("XOR", "XNOR"):
        # Start with no faults having an odd number of occurrences.
        propagated = set()
        # Process every receiving pin, including repeated uses of the same source signal.
        for faults in lists:
            # Toggle membership so a fault arriving on two pins cancels rather than propagates.
            propagated.symmetric_difference_update(faults)
        # XNOR inversion preserves the same set of output-flipping faults as XOR.
        return propagated
    # AND-like and OR-like gates require special handling of controlling input values.
    if kind in ("AND", "NAND", "OR", "NOR"):
        # Zero controls AND/NAND; one controls OR/NOR, regardless of the other inputs.
        controlling = 0 if kind in ("AND", "NAND") else 1
        # Collect fault lists on inputs whose healthy values already control the output.
        blocking_lists = [
            # Supply the next value or argument in the operation begun above.
            faults for bit, faults in zip(bits, lists, strict=True) if bit == controlling
        # Finish the ordered collection of entries begun above.
        ]
        # Collect lists on inputs that must retain their noncontrolling values.
        other_lists = [
            # Supply the next value or argument in the operation begun above.
            faults for bit, faults in zip(bits, lists, strict=True) if bit != controlling
        # Finish the ordered collection of entries begun above.
        ]
        # With no controlling input, flipping any input changes the gate output.
        if not blocking_lists:
            # A union keeps every fault that flips at least one input pin.
            return set().union(*lists)
        # A detectable fault must flip every controlling input, starting with the first one.
        propagated = blocking_lists[0].copy()
        # Require that the same individual fault flips all remaining controlling inputs too.
        for faults in blocking_lists[1:]:
            # Intersection retains only fault identities present in every controlling list.
            propagated.intersection_update(faults)
        # A simultaneous flip on a noncontrolling input would block the changed output.
        for faults in other_lists:
            # Subtract those faults to handle reconvergent paths without false detections.
            propagated.difference_update(faults)
        # NAND/NOR inversion does not change which faults flip the output.
        return propagated
    # Reject unsupported primitives instead of silently returning an incomplete fault list.
    raise ValueError(f"Unsupported gate: {kind}")


# Compute exact per-output detection sets in one deductive propagation pass.
def deductive_output_faults(
    # Accept the same validated circuit and binary input formats as the original simulator.
    circuit: Circuit,
    # Prepare the input bit pattern or pattern collection for this calculation.
    pattern: Mapping[str, int] | Sequence[int],
    # Return a separate immutable detection set for each primary output.
) -> dict[str, frozenset[Fault]]:
    """Map primary outputs to faults that flip them for one pattern.

    Evaluate healthy logic once, then propagate explicit fault sets in gate order.
    Lists refer to single faults considered separately, never simultaneous faults.
    Branch lists are local to their receiving pin or observed output port.
    """
    # Validate the pattern and calculate all healthy signal values once.
    healthy = simulate(circuit, pattern)
    # Use membership checks to introduce only sites in the unchanged declared universe.
    universe = frozenset(fault_universe(circuit))
    # Keep a separate fault set for each signal stem throughout this pattern's evaluation.
    signal_faults = {}
    # Each primary input can initially differ only because of its own active stem fault.
    for signal in circuit.inputs:
        # Only the stuck-at value opposite the healthy bit is activated by this pattern.
        signal_faults[signal] = {Fault(f"stem:{signal}", 1 - healthy[signal])}
    # Visit each gate once after its input signals and fault sets have been established.
    for gate in circuit.gates:
        # Collect the healthy values at this gate's input pins.
        bits = tuple(healthy[signal] for signal in gate.inputs)
        # Prepare independent receiving-pin lists rather than mutating any source stem list.
        pin_lists = []
        # Keep each receiving pin distinct, including repeated connections from one signal.
        for pin, signal in enumerate(gate.inputs):
            # Copy the source stem's upstream effects for this receiver alone.
            faults = signal_faults[signal].copy()
            # Construct the one branch fault that would flip this pin's healthy value.
            branch = Fault(f"pin:{gate.output}:{pin}", 1 - healthy[signal])
            # Single-receiver signals have no separate branch site in our fault universe.
            if branch in universe:
                # Add the activated branch fault only to its receiving pin's list.
                faults.add(branch)
            # Preserve the list order so it corresponds exactly to the healthy input bits.
            pin_lists.append(faults)
        # Apply the gate's set rule, including common-fault cancellation or blocking.
        propagated = _propagate_faults(gate.kind, bits, pin_lists)
        # Add the activated output-stem fault after propagating upstream effects.
        propagated.add(Fault(f"stem:{gate.output}", 1 - healthy[gate.output]))
        # Store this output list for every later gate receiving the same signal.
        signal_faults[gate.output] = propagated
    # Separate output-port observations from internal stem lists used by downstream gates.
    output_faults = {}
    # Preserve output declaration order in the returned dictionary.
    for signal in circuit.outputs:
        # Start with faults that flip the signal driving this primary output.
        faults = signal_faults[signal].copy()
        # Construct the activated output-port branch fault, if that site exists.
        branch = Fault(f"output:{signal}", 1 - healthy[signal])
        # Add the branch only when the observed signal has multiple receivers.
        if branch in universe:
            # Affect this observation without changing any internal gate's inputs.
            faults.add(branch)
        # Freeze each returned set so callers cannot accidentally alter its contents.
        output_faults[signal] = frozenset(faults)
    # Return complete per-output lists; nothing is dropped based on earlier patterns.
    return output_faults


# Make deductive propagation the default labeling API while preserving its return type.
def detect_faults(circuit: Circuit, pattern: Mapping[str, int] | Sequence[int]) -> frozenset[Fault]:
    """Return every single stuck-at fault detected at any primary output, deductively."""
    # Propagate fault sets through the circuit without a loop of individual faulty simulations.
    output_faults = deductive_output_faults(circuit, pattern)
    # A fault is detected if it flips at least one output; overlapping detections count once.
    return frozenset().union(*output_faults.values())
