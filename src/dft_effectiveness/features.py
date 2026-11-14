"""Fixed-width circuit and healthy-logic features, with no fault-label dependency."""

from collections import Counter
from collections.abc import Mapping, Sequence

from dft_effectiveness.netlist import Circuit
from dft_effectiveness.simulation import simulate

# Version the meanings and order of the numeric columns independently of learned models.
FEATURE_SCHEMA_VERSION = "dft_features_v1"
# Use the loader's canonical primitive names, including BUF for the BUFF alias.
GATE_TYPES = ("AND", "NAND", "OR", "NOR", "XOR", "XNOR", "NOT", "BUF")
# Divide positive gate depths into three fixed intervals relative to maximum gate depth.
DEPTH_GROUPS = ("early", "middle", "late")
# Name the topology-only measurements that stay constant across patterns on one circuit.
STRUCTURAL_BASE_NAMES = (
    # Count primary inputs without assuming their names or bit positions have universal meaning.
    "input_count",
    # Count observed primary-output ports.
    "output_count",
    # Count gate definitions, rather than inferring them from the circuit name.
    "gate_count",
    # Count unique primary-input and gate-output signals.
    "signal_count",
    # Measure the longest number of gates from a primary input to any gate output.
    "max_depth",
    # Average the number of input pins across gate definitions.
    "mean_gate_fanin",
    # Average receiving-pin and output-port counts across all signals.
    "mean_signal_fanout",
    # Measure the fraction of signals with more than one receiver.
    "fanout_signal_fraction",
    # Finish the base topology feature names.
)
# Include group sizes so an absent group is distinguishable from a present all-zero group.
STATIC_FEATURE_NAMES = (
    # Begin with circuit-wide counts and topology measurements.
    STRUCTURAL_BASE_NAMES
    # Add one structural fraction for each supported gate type.
    + tuple(f"gate_fraction_{kind.lower()}" for kind in GATE_TYPES)
    # Add the fraction of gates belonging to each normalized depth interval.
    + tuple(f"depth_fraction_{group}" for group in DEPTH_GROUPS)
    # Finish the complete topology-only column order.
)
# Name pattern-dependent measurements that use only the current healthy logic values.
PATTERN_BASE_NAMES = (
    # Summarize the current input vector without creating circuit-specific bit columns.
    "input_one_fraction",
    # Include every gate output, including those also declared as primary outputs.
    "gate_output_one_fraction",
    # Summarize the logic values actually visible at the circuit's output ports.
    "output_one_fraction",
    # Give a signal one vote for each receiving pin or output port it drives.
    "fanout_weighted_one_fraction",
    # Give deeper gate outputs proportionally more weight than shallower ones.
    "depth_weighted_one_fraction",
    # Finish the circuit-wide healthy-value feature names.
)
# Keep the same pattern-dependent columns even when a circuit lacks a particular primitive.
PATTERN_FEATURE_NAMES = (
    # Start with the circuit-wide healthy-value summaries.
    PATTERN_BASE_NAMES
    # Summarize healthy output values separately for each primitive type.
    + tuple(f"gate_one_fraction_{kind.lower()}" for kind in GATE_TYPES)
    # Summarize healthy output values separately for each normalized depth interval.
    + tuple(f"depth_one_fraction_{group}" for group in DEPTH_GROUPS)
    # Finish the pattern-dependent column order.
)
# Provide one explicit whitelist of model-input columns, excluding IDs, raw vectors, and labels.
FEATURE_NAMES = STATIC_FEATURE_NAMES + PATTERN_FEATURE_NAMES


# Define a finite value for groups that have no members or no total weight.
def _ratio(numerator: int, denominator: int) -> float:
    # Use zero for an empty group; its structural size feature identifies the absence.
    return numerator / denominator if denominator else 0.0


# Prepare topology once, then evaluate independent patterns using only healthy simulation.
class FeatureExtractor:
    """Extract schema-v1 features from a validated circuit and binary input pattern.

    No candidate labels, fault lists, dataset statistics, or fitted parameters are
    accepted. Results are independent of candidate order and all other patterns.
    Construct circuits with read_bench or parse_bench before using this class.
    """

    # Precompute circuit structure without consulting any candidate or fault simulation.
    def __init__(self, circuit: Circuit) -> None:
        # Retain the immutable validated circuit for subsequent healthy evaluations.
        self._circuit = circuit
        # Give each primary input depth zero because no gate precedes it.
        depths = dict.fromkeys(circuit.inputs, 0)
        # Evaluate depths in the same dependency order used by healthy simulation.
        for gate in circuit.gates:
            # A gate is one level deeper than its deepest driving signal.
            depths[gate.output] = 1 + max(depths[signal] for signal in gate.inputs)
        # Include every receiving pin, including repeated uses of one signal at a gate.
        fanout = Counter(signal for gate in circuit.gates for signal in gate.inputs)
        # An observed primary-output port is also a receiver of its driving signal.
        fanout.update(circuit.outputs)
        # Keep only gate outputs for gate-level and depth-level summaries.
        gate_signals = tuple(gate.output for gate in circuit.gates)
        # Handle a gate-free circuit by retaining the input-only maximum depth of zero.
        maximum_depth = max(depths.values())
        # Group gate outputs by canonical primitive name without depending on signal names.
        type_groups = {
            # Associate each primitive name with the outputs of all gates of that type.
            kind: tuple(g.output for g in circuit.gates if g.kind == kind) for kind in GATE_TYPES
        # Finish the named collection of fields begun above.
        }
        # Allocate every depth group even when one or more will remain empty.
        depth_groups = {group: [] for group in DEPTH_GROUPS}
        # Assign every gate to a fixed normalized-depth interval, not a sample-fitted quantile.
        for signal in gate_signals:
            # Integer arithmetic gives bins (0, 1/3], (1/3, 2/3], and (2/3, 1].
            index = (3 * depths[signal] - 1) // maximum_depth
            # Keep the signal in its one corresponding depth interval.
            depth_groups[DEPTH_GROUPS[index]].append(signal)
        # Store the structural weights used by the two pattern-dependent weighted means.
        self._weights = {"fanout": fanout, "depth": depths}
        # Precompute each weight total so extraction need not recalculate denominators.
        self._weight_totals = {
            # Sum each weighting scheme's values to obtain its averaging denominator.
            name: sum(weights.values()) for name, weights in self._weights.items()
        # Finish the named collection of fields begun above.
        }
        # Define all unweighted healthy-value summaries in their public column order.
        self._groups = {
            # Primary-input averaging uses declaration order but never the numeric signal names.
            "input_one_fraction": circuit.inputs,
            # Include every gate output, including primary outputs driven by gates.
            "gate_output_one_fraction": gate_signals,
            # Observe primary outputs in declaration order, including direct input outputs.
            "output_one_fraction": circuit.outputs,
            # Finish the three circuit-wide unweighted groups.
        }
        # Add one healthy-value group for each supported primitive type.
        self._groups.update(
            # Give each primitive's output-signal group its public feature name.
            {f"gate_one_fraction_{kind.lower()}": nodes for kind, nodes in type_groups.items()}
        # Close the function arguments or grouped expression begun above.
        )
        # Freeze depth-group membership so it cannot change while patterns are processed.
        self._groups.update(
            # Give each depth interval a named group with immutable signal membership.
            {f"depth_one_fraction_{group}": tuple(nodes) for group, nodes in depth_groups.items()}
        # Close the function arguments or grouped expression begun above.
        )
        # Calculate topology-only features once for the entire candidate pool.
        self._static = {
            # Retain the actual number of declared primary inputs.
            "input_count": float(len(circuit.inputs)),
            # Retain the actual number of declared primary outputs.
            "output_count": float(len(circuit.outputs)),
            # Retain the actual number of gate definitions.
            "gate_count": float(len(circuit.gates)),
            # Include unused inputs and all gate outputs in the signal count.
            "signal_count": float(len(circuit.signals)),
            # Use the longest gate depth across the whole unpruned circuit.
            "max_depth": float(maximum_depth),
            # Return zero for the average fanin when there are no gates.
            "mean_gate_fanin": _ratio(
                # Divide the total number of gate-input pins by the number of gates.
                sum(len(g.inputs) for g in circuit.gates), len(circuit.gates)
            # Close the function arguments or grouped expression begun above.
            ),
            # Include zero-receiver signals in the mean-fanout denominator.
            "mean_signal_fanout": _ratio(sum(fanout.values()), len(circuit.signals)),
            # A signal is a fanout signal only when it drives at least two receivers.
            "fanout_signal_fraction": _ratio(
                # Divide the count of signals with multiple receivers by all signal count.
                sum(fanout[s] > 1 for s in circuit.signals), len(circuit.signals)
            # Close the function arguments or grouped expression begun above.
            ),
            # Finish the circuit-wide topology measurements.
        }
        # Add gate-type proportions, using zero for absent primitive types.
        for kind, nodes in type_groups.items():
            # Normalize by the number of gates rather than by the number of input pins.
            self._static[f"gate_fraction_{kind.lower()}"] = _ratio(len(nodes), len(circuit.gates))
        # Add group-size context for the normalized depth summaries.
        for group, nodes in depth_groups.items():
            # Use zero for all three fractions in a gate-free circuit.
            self._static[f"depth_fraction_{group}"] = _ratio(len(nodes), len(circuit.gates))

    # Build a fresh numeric feature record for one independent candidate pattern.
    def extract(self, pattern: Mapping[str, int] | Sequence[int]) -> dict[str, float]:
        # Validate the complete input vector and run exactly one healthy circuit evaluation.
        values = simulate(self._circuit, pattern)
        # Copy the cached structure so returned dictionaries never share mutable feature state.
        features = self._static.copy()
        # Calculate a one-fraction independently for every fixed signal group.
        for name, nodes in self._groups.items():
            # Empty groups use zero, with their structural fractions documenting absence.
            features[name] = _ratio(sum(values[signal] for signal in nodes), len(nodes))
        # Combine healthy bits with static receiver-count and depth weights.
        for name, weights in self._weights.items():
            # Weight each signal by its topology rather than by any observed fault label.
            numerator = sum(weight * values[signal] for signal, weight in weights.items())
            # Use zero for a zero-weight circuit, such as depth weights with no gates.
            features[f"{name}_weighted_one_fraction"] = _ratio(numerator, self._weight_totals[name])
        # Return exactly the versioned whitelist in a stable order for every circuit.
        return {name: features[name] for name in FEATURE_NAMES}
