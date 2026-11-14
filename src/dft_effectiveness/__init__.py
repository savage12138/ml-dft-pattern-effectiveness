"""DFT candidate-pattern effectiveness research package."""

from dft_effectiveness.faults import (
    Fault,
    deductive_output_faults,
    detect_faults,
    detect_faults_serial,
    fault_universe,
    simulate_fault,
)
from dft_effectiveness.netlist import Circuit, Gate, NetlistError, parse_bench, read_bench
from dft_effectiveness.simulation import simulate

# List the classes and functions intended as this package's public interface.
__all__ = [
    # Expose this named class or function through the package's public interface.
    "Circuit",
    # Expose this named class or function through the package's public interface.
    "Fault",
    # Expose this named class or function through the package's public interface.
    "Gate",
    # Expose this named class or function through the package's public interface.
    "NetlistError",
    # Expose per-output deductive lists for inspection and independent validation.
    "deductive_output_faults",
    # Expose this named class or function through the package's public interface.
    "detect_faults",
    # Keep the former serial implementation available as an explicit reference.
    "detect_faults_serial",
    # Expose this named class or function through the package's public interface.
    "fault_universe",
    # Expose this named class or function through the package's public interface.
    "parse_bench",
    # Expose this named class or function through the package's public interface.
    "read_bench",
    # Expose this named class or function through the package's public interface.
    "simulate",
    # Expose this named class or function through the package's public interface.
    "simulate_fault",
# Finish the ordered collection of entries begun above.
]
