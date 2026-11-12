"""Independent raw-BENCH-to-Verilog reference; never imports the Python simulator."""

import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


# Read the benchmark separately so the cross-check does not reuse our BENCH loader.
def read_reference(path):
    # Preserve the raw file's primary-input declaration order.
    inputs = []
    # Preserve the raw file's primary-output declaration order.
    outputs = []
    # Keep gate definitions in source order; Verilog resolves their dependencies.
    gates = []
    # Process each line of the original file without modifying it.
    for raw in Path(path).read_text().splitlines():
        # Remove comments and spaces before interpreting a statement.
        line = raw.partition("#")[0].strip()
        # Skip empty lines left by blank lines or comments.
        if not line:
            # Move directly to the next source line.
            continue
        # Identify primary-input declarations independently of the production parser.
        if line.upper().startswith("INPUT("):
            # Extract the input name between parentheses.
            inputs.append(line[line.index("(") + 1 : line.rindex(")")].strip())
        # Identify output declarations using the same simple source-text convention.
        elif line.upper().startswith("OUTPUT("):
            # Extract the output name while preserving its place in the file.
            outputs.append(line[line.index("(") + 1 : line.rindex(")")].strip())
        # All other nonempty lines must be gate definitions in this reference subset.
        else:
            # Separate the output wire name from the gate expression.
            target, expression = line.split("=", 1)
            # Separate the primitive name from its input list.
            kind, arguments = expression.split("(", 1)
            # Turn the comma-separated arguments into an ordered tuple of signals.
            pins = tuple(value.strip() for value in arguments.rstrip(") ").split(","))
            # Retain names and primitive types without using production Gate objects.
            gates.append((target.strip(), kind.strip().upper(), pins))
    # Return only the raw description needed to generate native Verilog expressions.
    return inputs, outputs, gates


# Locate either a normal Icarus installation or the project-local extracted package.
def tool_commands(root):
    # Define the optional local installation directory, which is excluded from Git.
    local = root / ".cache/iverilog/usr"
    # Prefer an explicit executable, then PATH, then the project-local compiler.
    compiler = os.environ.get("IVERILOG") or shutil.which("iverilog")
    # Look for a user-specified or normally installed Verilog runtime too.
    runtime = os.environ.get("VVP") or shutil.which("vvp")
    # Fall back to the local package only if no compiler was configured.
    if compiler is None and (local / "bin/iverilog").is_file():
        # Use an absolute path because compilation runs in a temporary directory.
        compiler = str(local / "bin/iverilog")
    # Use the local runtime when no normal runtime was found.
    if runtime is None and (local / "bin/vvp").is_file():
        # Point at the extracted runtime executable.
        runtime = str(local / "bin/vvp")
    # Require both tools rather than silently skipping independent validation.
    if compiler is None or runtime is None:
        # Explain the reproducible installation path documented by the project.
        raise RuntimeError("Install Icarus Verilog or run bash scripts/setup_iverilog.sh.")
    # Start the compiler command as an argument list, avoiding shell interpolation.
    command = [compiler]
    # Allow a custom compiler support-directory override.
    base = os.environ.get("IVERILOG_BASE")
    # A locally extracted compiler needs its matching support files explicitly.
    if base is None and compiler == str(local / "bin/iverilog"):
        # Select the support directory packaged for this Linux architecture.
        base = str(local / "lib/x86_64-linux-gnu/ivl")
    # Add the support-directory option only when needed.
    if base:
        # Keep the option and path as separate command arguments.
        command.extend(["-B", base])
    # Return the compiler command and runtime executable for subsequent invocations.
    return command, runtime


# Generate and run an independent native-Verilog model for every requested pattern.
def reference_outputs(path, patterns, root):
    # Obtain circuit connectivity using the separate source-text parser above.
    inputs, outputs, gates = read_reference(path)
    # Count each receiver independently from the production fault-universe function.
    fanout = Counter(pin for _, _, pins in gates for pin in pins)
    # Treat output ports as receivers of their corresponding internal signals.
    fanout.update(outputs)
    # Enumerate all stems directly from primary inputs and source gate definitions.
    signals = inputs + [target for target, _, _ in gates]
    # Map arbitrary BENCH names to safe generated Verilog wire names.
    wires = {signal: f"n{index}" for index, signal in enumerate(signals)}
    # Start the independent site list with every signal stem.
    sites = [f"stem:{signal}" for signal in signals]
    # Add individual gate-input branches where a driving signal has multiple receivers.
    sites += [
        # Supply this readable text, inserting calculated values where braces appear.
        f"pin:{target}:{i}"
        # Generate one item for each value in this sequence.
        for target, _, pins in gates
        # Generate one item for each value in this sequence.
        for i, s in enumerate(pins)
        # Keep this value only when the condition in the expression is satisfied.
        if fanout[s] > 1
    # Finish the ordered collection of entries begun above.
    ]
    # Add output-port branches only where the output signal also has another receiver.
    sites += [f"output:{signal}" for signal in outputs if fanout[signal] > 1]
    # Sort identifiers so comparison never relies on the production enumeration order.
    fault_ids = sorted(f"{site}/sa{bit}" for site in sites for bit in (0, 1))
    # Associate each independent fault identifier with a Verilog selector number.
    selectors = {identifier: index for index, identifier in enumerate(fault_ids)}

    # Wrap a healthy expression in a selectable single-fault injection expression.
    def injected(site, expression):
        # A site absent from this universe has no independent branch fault.
        if f"{site}/sa0" not in selectors:
            # Preserve the healthy expression without adding an injection switch.
            return expression
        # Find the selector corresponding to a forced zero at this location.
        zero = selectors[f"{site}/sa0"]
        # Find the selector corresponding to a forced one at this location.
        one = selectors[f"{site}/sa1"]
        # Only one selector is active, so at most one site changes in each simulation.
        return f"((fault_id == {zero}) ? 1'b0 : (fault_id == {one}) ? 1'b1 : {expression})"

    # Declare the testbench module and one shared single-fault selector.
    lines = ["module reference;", "integer fault_id;", "integer pattern_id;"]
    # Declare the primary-input vector using the original input ordering.
    lines.append(f"reg [{len(inputs) - 1}:0] bits;")
    # Allocate a memory containing the test patterns passed from Python.
    lines.append(f"reg [{len(inputs) - 1}:0] patterns [0:{len(patterns) - 1}];")
    # Declare every circuit wire before assigning any expressions to it.
    lines.extend(f"wire {wire};" for wire in wires.values())
    # Connect each input vector bit to its potentially faulty primary-input stem.
    for index, signal in enumerate(inputs):
        # The leftmost input bit corresponds to the first declared primary input.
        expression = injected(f"stem:{signal}", f"bits[{len(inputs) - 1 - index}]")
        # Use a continuous assignment so Verilog, not Python, propagates changes.
        lines.append(f"assign {wires[signal]} = {expression};")
    # Build native Verilog expressions for all source gate definitions.
    for target, kind, pins in gates:
        # Apply branch injection independently at each receiving gate pin.
        arguments = [injected(f"pin:{target}:{i}", wires[s]) for i, s in enumerate(pins)]
        # Represent one-input buffers as a direct wire expression.
        if kind in ("BUF", "BUFF"):
            # Pass the single input through unchanged.
            expression = arguments[0]
        # Represent inversion with the native bitwise NOT operator.
        elif kind == "NOT":
            # Invert the one-bit gate input.
            expression = f"~({arguments[0]})"
        # Represent multi-input Boolean primitives using reduction operators.
        else:
            # Map gate names to native operators instead of Python Boolean functions.
            operator = {"AND": "&", "NAND": "~&", "OR": "|", "NOR": "~|", "XOR": "^", "XNOR": "~^"}[
                # Supply the next value or argument in the operation begun above.
                kind
            # Finish the ordered collection of entries begun above.
            ]
            # Apply the reduction to the concatenation of all one-bit arguments.
            expression = operator + "{" + ", ".join(arguments) + "}"
        # Allow a stem fault to replace the result of the complete gate expression.
        expression = injected(f"stem:{target}", expression)
        # Let Verilog evaluate gate dependencies from its continuous assignments.
        lines.append(f"assign {wires[target]} = {expression};")
    # Apply any primary-output branch injection only at the observation point.
    observed = [injected(f"output:{s}", wires[s]) for s in outputs]
    # Preserve output declaration order when formatting the observed bit vector.
    output_vector = "{" + ", ".join(observed) + "}"
    # Start a Verilog block that reads test vectors and iterates through patterns.
    lines += ["initial begin", '$readmemb("vectors.mem", patterns);']
    # Use a deterministic loop so every requested pattern is checked.
    lines.append(f"for (pattern_id=0; pattern_id<{len(patterns)}; pattern_id=pattern_id+1) begin")
    # Drive the next pattern and iterate through healthy mode followed by every fault.
    lines += [
        # Include this literal name or text in the surrounding collection.
        "bits = patterns[pattern_id];",
        # Supply this readable text, inserting calculated values where braces appear.
        f"for (fault_id=-1; fault_id<{len(fault_ids)}; fault_id=fault_id+1) begin",
    # Finish the ordered collection of entries begun above.
    ]
    # Wait one simulation unit to settle the combinational model before observing it.
    lines.append(f'#1; $display("DFT %0d %0d %b", pattern_id, fault_id, {output_vector});')
    # Close both loops and finish the standalone simulation.
    lines += ["end", "end", "$finish;", "end", "endmodule"]
    # Resolve tool paths before entering a temporary working directory.
    compiler, runtime = tool_commands(root)
    # Record the actual reference compiler version for the validation report.
    version = subprocess.run(compiler + ["-V"], check=True, capture_output=True, text=True)
    # Keep generated Verilog and executable files outside the versioned source tree.
    with tempfile.TemporaryDirectory(prefix="dft-iverilog-") as directory:
        # Convert the temporary-directory name to a convenient filesystem path.
        work = Path(directory)
        # Write the independently generated Verilog model.
        (work / "reference.v").write_text("\n".join(lines) + "\n")
        # Write each input pattern as one binary string in declaration order.
        (work / "vectors.mem").write_text("\n".join("".join(map(str, p)) for p in patterns) + "\n")
        # Compile the reference model and stop immediately on a compiler error.
        subprocess.run(
            # Supply the next value or argument in the operation begun above.
            compiler + ["-g2012", "-s", "reference", "-o", "run.vvp", "reference.v"],
            # Configure this call's cwd option.
            cwd=work,
            # Configure this call's check option.
            check=True,
            # Configure this call's capture output option.
            capture_output=True,
            # Configure this call's text option.
            text=True,
            # Store timeout for use in the following steps.
            timeout=60,
        # Close the function arguments or grouped expression begun above.
        )
        # Execute the compiled model with a bounded runtime and collect its output.
        run = subprocess.run(
            # Supply the next value or argument in the operation begun above.
            [runtime, "run.vvp"], cwd=work, check=True, capture_output=True, text=True, timeout=120
        # Close the function arguments or grouped expression begun above.
        )
    # Store each output vector under its pattern and fault-selector pair.
    observations = {}
    # Ignore tool status lines and read only records produced by our testbench.
    for line in run.stdout.splitlines():
        # Recognize the explicit record prefix from the Verilog display statement.
        if line.startswith("DFT "):
            # Separate the two indices from the binary output string.
            _, pattern_id, fault_id, bits = line.split()
            # Reject unknown or high-impedance values instead of interpreting them as bits.
            if len(bits) != len(outputs) or set(bits) - {"0", "1"}:
                # Surface invalid reference behavior as a validation failure.
                raise ValueError(f"Nonbinary or incorrectly sized Verilog output: {line}")
            # Identify the single observation uniquely.
            key = (int(pattern_id), int(fault_id))
            # Reject repeated observations that could hide missing simulation cases.
            if key in observations:
                # Make malformed reference output fail loudly.
                raise ValueError(f"Duplicate Verilog observation: {key}")
            # Save the reference outputs as an immutable tuple of binary integers.
            observations[key] = tuple(map(int, bits))
    # Require exactly one healthy and one-per-fault observation for every pattern.
    if len(observations) != len(patterns) * (1 + len(fault_ids)):
        # Prevent partial tool output from being mistaken for successful validation.
        raise ValueError("Verilog produced an incomplete set of observations.")
    # Return independent identities, ordering information, outputs, and tool provenance.
    return inputs, outputs, fault_ids, observations, version.stdout.splitlines()[0]
