"""Draw the complete c17 NAND schematic with Matplotlib, using checked BENCH wiring."""

import os
from pathlib import Path

from dft_effectiveness import read_bench


# Generate a reproducible schematic without requiring a separate drawing package.
def main():
    # Locate the repository from this file, regardless of the caller's current directory.
    root = Path(__file__).resolve().parents[1]
    # Keep plotting caches in a writable directory inside the project.
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
    # Select a backend that can save figures without opening a desktop window.
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path as DrawingPath

    # Keep SVG element identifiers stable when regenerating the same diagram.
    plt.rcParams["svg.hashsalt"] = "c17-circuit"
    # Load the actual source circuit so the drawing can check every connection.
    circuit = read_bench(root / "data/raw/c17.bench")
    # Position the six gates by their output signal names; each value is a left edge and center.
    positions = {
        # Place the NAND driven by primary inputs 1 and 3 in the upper left.
        "10": (5.0, 8.5),
        # Place the NAND driven by primary inputs 3 and 6 in the lower left.
        "11": (5.0, 4.5),
        # Place the NAND driven by input 2 and signal 11 in the middle column.
        "16": (10.0, 6.5),
        # Place the NAND driven by signal 11 and input 7 below signal 16's gate.
        "19": (10.0, 1.5),
        # Place the upper primary-output NAND in the final column.
        "22": (15.0, 8.5),
        # Place the lower primary-output NAND in the final column.
        "23": (15.0, 4.5),
        # Finish the mapping of gate names to schematic coordinates.
    }
    # Require the exact gate set and two-input NAND primitives represented by this schematic.
    if set(positions) != {gate.output for gate in circuit.gates}:
        # Refuse a changed circuit instead of drawing an incomplete or misleading diagram.
        raise ValueError("The c17 gate set has changed; update the schematic layout.")
    # Check that every symbol will correctly represent its source primitive.
    if any(gate.kind != "NAND" or len(gate.inputs) != 2 for gate in circuit.gates):
        # A different primitive or pin count needs a different gate symbol.
        raise ValueError("This schematic requires six two-input NAND gates.")
    # Preserve the original port ordering and layout assumptions.
    if circuit.inputs != ("1", "2", "3", "6", "7") or circuit.outputs != ("22", "23"):
        # Do not silently relabel ports if the underlying benchmark changes.
        raise ValueError("The c17 primary ports have changed; update the schematic layout.")
    # Place primary inputs in their original declaration order from top to bottom.
    input_heights = {"1": 9.0, "2": 7.0, "3": 5.0, "6": 3.0, "7": 1.0}
    # Route each named source to a specific receiving gate and zero-based input pin.
    routes = {
        # Connect input 1 directly to the top pin of gate 10.
        ("1", "10", 0): [(1.0, 9.0), (5.0, 9.0)],
        # Branch input 3 upward from its junction to the lower pin of gate 10.
        ("3", "10", 1): [(3.0, 5.0), (3.0, 8.0), (5.0, 8.0)],
        # Carry input 3 through its junction to the top pin of gate 11.
        ("3", "11", 0): [(1.0, 5.0), (5.0, 5.0)],
        # Raise input 6 slightly before it enters the lower pin of gate 11.
        ("6", "11", 1): [(1.0, 3.0), (4.0, 3.0), (4.0, 4.0), (5.0, 4.0)],
        # Carry input 2 to gate 16; a bridge drawn later distinguishes its crossing.
        ("2", "16", 0): [(1.0, 7.0), (10.0, 7.0)],
        # Route signal 11 from its output bubble through a junction to gate 16.
        ("11", "16", 1): [(7.16, 4.5), (8.5, 4.5), (8.5, 6.0), (10.0, 6.0)],
        # Branch signal 11 downward from that same junction to gate 19.
        ("11", "19", 0): [(8.5, 4.5), (8.5, 2.0), (10.0, 2.0)],
        # Carry input 7 directly to the lower pin of gate 19.
        ("7", "19", 1): [(1.0, 1.0), (10.0, 1.0)],
        # Route signal 10 above the middle column to the top pin of output gate 22.
        ("10", "22", 0): [(7.16, 8.5), (8.0, 8.5), (8.0, 9.0), (15.0, 9.0)],
        # Route signal 16 through its fanout junction to the lower pin of gate 22.
        ("16", "22", 1): [(12.16, 6.5), (13.0, 6.5), (13.0, 8.0), (15.0, 8.0)],
        # Branch signal 16 downward to the upper pin of output gate 23.
        ("16", "23", 0): [(13.0, 6.5), (13.0, 5.0), (15.0, 5.0)],
        # Route signal 19 up to the lower pin of output gate 23.
        ("19", "23", 1): [(12.16, 1.5), (14.0, 1.5), (14.0, 4.0), (15.0, 4.0)],
        # Finish the complete set of twelve gate-input connections.
    }
    # Read every actual source-to-pin connection from the parsed benchmark.
    connections = {
        # Identify each connection by its driver, receiving gate, and input-pin number.
        (source, gate.output, pin)
        # Visit every gate in the actual parsed netlist.
        for gate in circuit.gates
        # Pair each input signal with its zero-based pin position on that gate.
        for pin, source in enumerate(gate.inputs)
    # Finish the complete collection of named circuit connections.
    }
    # Require the drawing to include exactly the netlist's connections, with none missing or added.
    if set(routes) != connections:
        # Make changed wiring visible rather than silently keeping an outdated schematic.
        raise ValueError("The drawing routes do not match the c17 BENCH connections.")
    # Create a wide figure so all gates and routed connections remain easy to follow.
    figure, axis = plt.subplots(figsize=(14, 8))
    # Use a dark wire color that remains legible on a white notebook background.
    wire_color = "#334155"
    # Draw all routes except input 2, which needs a small bridge over input 3's branch.
    for connection, points in routes.items():
        # Defer that one crossing so it can be drawn without implying a junction.
        if connection == ("2", "16", 0):
            # Continue with the other wires before drawing the crossing bridge.
            continue
        # Separate the route's horizontal and vertical coordinates for Matplotlib.
        horizontal, vertical = zip(*points, strict=True)
        # Draw the complete wire as straight horizontal and vertical segments.
        axis.plot(horizontal, vertical, color=wire_color, linewidth=2, zorder=1)
    # Describe a raised wire bridge where input 2 passes across input 3's vertical branch.
    bridge_points = [(1.0, 7.0), (2.75, 7.0), (2.75, 7.34), (3.25, 7.34), (3.25, 7.0), (10.0, 7.0)]
    # Use a cubic curve for the bridge and straight segments on either side.
    bridge_codes = [
        # Begin a new path at the corresponding coordinate.
        DrawingPath.MOVETO,
        # Draw a straight segment to the corresponding coordinate.
        DrawingPath.LINETO,
        # Use this coordinate as part of a cubic curve for the rounded shape.
        DrawingPath.CURVE4,
        # Use this coordinate as part of a cubic curve for the rounded shape.
        DrawingPath.CURVE4,
        # Use this coordinate as part of a cubic curve for the rounded shape.
        DrawingPath.CURVE4,
        # Draw a straight segment to the corresponding coordinate.
        DrawingPath.LINETO,
    # Finish the ordered collection of drawing coordinates or instructions.
    ]
    # Create the bridge as an unfilled wire path.
    bridge = PathPatch(
        # Combine the bridge coordinates with their straight-line and curve instructions.
        DrawingPath(bridge_points, bridge_codes),
        # Keep the bridge unfilled so it appears as a wire rather than a solid shape.
        fill=False,
        # Use the same dark color as the surrounding wires and labels.
        color=wire_color,
        # Use a two-point stroke so symbols and wires remain legible.
        linewidth=2,
        # Place the bridge above ordinary wires so its separation is visible.
        zorder=2,
    # Finish the function call or grouped expression begun above.
    )
    # Add a white outline so the crossed vertical wire appears to pass behind the bridge.
    bridge.set_path_effects(
        # Draw a wider white stroke underneath the normal wire to separate the crossing.
        [patheffects.Stroke(linewidth=6, foreground="white"), patheffects.Normal()]
    # Finish the function call or grouped expression begun above.
    )
    # Add the separated crossing to the schematic.
    axis.add_patch(bridge)
    # Draw a conventional AND-shaped body followed by an inversion bubble for each NAND gate.
    for signal, (left, center) in positions.items():
        # Outline the flat left edge and rounded right edge using two cubic curves.
        vertices = [
            # Place a point at the gate body's lower-left corner.
            (left, center - 0.9),
            # Place a point at the gate body's upper-left corner.
            (left, center + 0.9),
            # End the flat top edge where the rounded right side begins.
            (left + 0.9, center + 0.9),
            # Set the first curve-control point for the rounded upper-right edge.
            (left + 1.397, center + 0.9),
            # Set the second curve-control point approaching the output side.
            (left + 1.8, center + 0.497),
            # Place the rightmost body point next to the inversion bubble.
            (left + 1.8, center),
            # Set the first curve-control point for the rounded lower-right edge.
            (left + 1.8, center - 0.497),
            # Set the second curve-control point approaching the flat bottom edge.
            (left + 1.397, center - 0.9),
            # End the rounded side where it meets the flat bottom edge.
            (left + 0.9, center - 0.9),
            # Place a point at the gate body's lower-left corner.
            (left, center - 0.9),
            # Place a point at the gate body's lower-left corner.
            (left, center - 0.9),
        # Finish the ordered collection of drawing coordinates or instructions.
        ]
        # Match each outline point to a move, straight segment, curve, or closing operation.
        codes = [
            # Begin a new path at the corresponding coordinate.
            DrawingPath.MOVETO,
            # Draw a straight segment to the corresponding coordinate.
            DrawingPath.LINETO,
            # Draw a straight segment to the corresponding coordinate.
            DrawingPath.LINETO,
            # Use this coordinate as part of a cubic curve for the rounded shape.
            DrawingPath.CURVE4,
            # Use this coordinate as part of a cubic curve for the rounded shape.
            DrawingPath.CURVE4,
            # Use this coordinate as part of a cubic curve for the rounded shape.
            DrawingPath.CURVE4,
            # Use this coordinate as part of a cubic curve for the rounded shape.
            DrawingPath.CURVE4,
            # Use this coordinate as part of a cubic curve for the rounded shape.
            DrawingPath.CURVE4,
            # Use this coordinate as part of a cubic curve for the rounded shape.
            DrawingPath.CURVE4,
            # Draw a straight segment to the corresponding coordinate.
            DrawingPath.LINETO,
            # Close the outline by returning to its starting point.
            DrawingPath.CLOSEPOLY,
        # Finish the ordered collection of drawing coordinates or instructions.
        ]
        # Create a lightly filled NAND body while leaving all surrounding wires visible.
        body = PathPatch(
            # Combine the gate-outline coordinates with their drawing instructions.
            DrawingPath(vertices, codes),
            # Fill the gate body with light blue so its boundary is easy to see.
            facecolor="#eff6ff",
            # Outline the NAND body or inversion bubble in blue.
            edgecolor="#1d4ed8",
            # Use a two-point stroke so symbols and wires remain legible.
            linewidth=2,
            # Place the gate symbol above the wires it connects to.
            zorder=3,
        # Finish the function call or grouped expression begun above.
        )
        # Add the gate body to the figure.
        axis.add_patch(body)
        # Add the small output circle that means logical inversion.
        axis.add_patch(
            # Create a circular symbol for logical inversion.
            Circle(
                # Center the inversion bubble just beyond the rounded gate body.
                (left + 1.98, center),
                # Give the bubble a radius that touches both the gate body and output wire.
                radius=0.18,
                # Use a white fill or background to keep the diagram clean and readable.
                facecolor="white",
                # Outline the NAND body or inversion bubble in blue.
                edgecolor="#1d4ed8",
                # Use a two-point stroke so symbols and wires remain legible.
                linewidth=2,
                # Place the gate symbol above the wires it connects to.
                zorder=3,
            # Finish the function call or grouped expression begun above.
            )
        # Finish the function call or grouped expression begun above.
        )
        # Label each gate with the BENCH name of its driven signal.
        axis.text(
            # Center the text horizontally within the gate body.
            left + 0.85,
            # Place the signal number slightly above the gate's vertical midpoint.
            center + 0.12,
            # Use the gate's output signal name as its displayed number.
            signal,
            # Center the label horizontally around its specified position.
            ha="center",
            # Center the label vertically around its specified position.
            va="center",
            # Make the gate number large enough to read in the full-circuit view.
            fontsize=14,
            # Use dark blue for text inside the gate symbols.
            color="#1e3a8a",
            # Emphasize the gate number with bold lettering.
            weight="bold",
        # Finish the function call or grouped expression begun above.
        )
        # Identify the primitive inside each symbol for readers new to circuit diagrams.
        axis.text(
            # Place the NAND label below the gate number in smaller dark-blue text.
            left + 0.85, center - 0.3, "NAND", ha="center", va="center", fontsize=9, color="#1e3a8a"
        # Finish the function call or grouped expression begun above.
        )
    # Mark the three fanout junctions; these are actual electrical connections.
    for point in ((3.0, 5.0), (8.5, 4.5), (13.0, 6.5)):
        # Fill each junction dot so it cannot be confused with an inversion bubble.
        axis.add_patch(Circle(point, radius=0.09, color=wire_color, zorder=4))
    # Label the five primary inputs using the same variables as the notebook equations.
    for signal, height in input_heights.items():
        # Place the input name just to the left of its wire.
        axis.text(0.65, height, rf"$x_{{{signal}}}$", ha="right", va="center", fontsize=17)
    # Label internal signals near their driving gate outputs.
    for signal in ("10", "11", "16", "19"):
        # Read the corresponding gate position from the checked layout.
        left, center = positions[signal]
        # Place the internal signal label just above the outgoing wire.
        axis.text(left + 2.3, center + 0.25, rf"$n_{{{signal}}}$", fontsize=13, color=wire_color)
    # Connect both final gate outputs to labeled primary-output ports.
    for signal in circuit.outputs:
        # Read the final gate's position so the output wire starts at its inversion bubble.
        left, center = positions[signal]
        # Extend the observed output to the right edge of the schematic.
        axis.plot([left + 2.16, 18.4], [center, center], color=wire_color, linewidth=2)
        # Use y22 and y23 to match the output-equation notation.
        axis.text(18.65, center, rf"$y_{{{signal}}}$", ha="left", va="center", fontsize=17)
    # Reserve space around the drawing for its title and explanatory legend.
    axis.set_xlim(-0.1, 20)
    # Keep the title, gates, and footnote within the vertical plotting limits.
    axis.set_ylim(-1.5, 10.6)
    # Preserve equal coordinate scales so circles and NAND symbols keep their shapes.
    axis.set_aspect("equal")
    # Hide chart axes because this figure represents wiring rather than numeric measurements.
    axis.axis("off")
    # Name the full circuit and show its port and gate counts.
    axis.text(0, 10.35, "c17 · complete circuit", fontsize=22, weight="bold", color="#0f172a")
    # Explain how gate labels correspond to the source netlist.
    axis.text(
        # Start this explanatory line at the left edge of the drawing.
        0,
        # Place the circuit-count subtitle just below the title.
        9.8,
        # Supply the explanatory label or status message shown to the reader.
        "5 inputs · 6 NAND gates · 2 outputs | Gate numbers match BENCH signal names",
        # Use a compact, readable size for the circuit-count subtitle.
        fontsize=11,
        # Use the same dark color as the surrounding wires and labels.
        color=wire_color,
    # Finish the function call or grouped expression begun above.
    )
    # Explain the symbol and connection conventions next to the drawing.
    axis.text(
        # Start this explanatory line at the left edge of the drawing.
        0,
        # Place the symbol legend below the lowest input wire.
        -0.25,
        # Supply the explanatory label or status message shown to the reader.
        "Open output circle = inversion    •    Filled dot = connected fanout    •    Wire bridge = no connection",
        # Size the legend to fit all connection conventions on one line.
        fontsize=10.5,
        # Use the same dark color as the surrounding wires and labels.
        color=wire_color,
    # Finish the function call or grouped expression begun above.
    )
    # Demonstrate the requested Boolean notation with the first NAND gate.
    axis.text(
        # Start this explanatory line at the left edge of the drawing.
        0,
        # Place the Boolean-notation example beneath the symbol legend.
        -1.0,
        # Supply the explanatory label or status message shown to the reader.
        r"Each gate is AND followed by inversion:  $n_{10}=\overline{x_1\cdot x_3}$",
        # Make the NAND equation large enough for the overbar and dot to be clear.
        fontsize=13,
        # Use the same dark color as the surrounding wires and labels.
        color=wire_color,
    # Finish the function call or grouped expression begun above.
    )
    # Choose a stable destination so the notebook and README can refer to the same figure.
    destination = root / "results/c17_circuit"
    # Keep a scalable vector version for reports and a PNG for notebook and GitHub display.
    for extension in ("svg", "png"):
        # Save the complete diagram with a white background and readable resolution.
        figure.savefig(
            # Choose either the SVG or PNG filename for this pass through the loop.
            destination.with_suffix(f".{extension}"),
            # Save the raster image at a resolution suitable for notebook reading and export.
            dpi=180,
            # Trim excess margins while retaining all labels and explanatory text.
            bbox_inches="tight",
            # Use a white fill or background to keep the diagram clean and readable.
            facecolor="white",
            # Omit run-time dates so unchanged drawings do not create needless Git differences.
            metadata={"Date": None},
        # Finish the function call or grouped expression begun above.
        )
    # Locate the vector file whose generated path commands may contain trailing spaces.
    svg = destination.with_suffix(".svg")
    # Remove insignificant line-end spaces so regenerated SVG files pass Git whitespace checks.
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    # Release plotting resources after writing both artifacts.
    plt.close(figure)
    # Report successful generation and the exact connection count checked against the source.
    print(
        # Supply the explanatory label or status message shown to the reader.
        f"Saved c17_circuit.svg and c17_circuit.png; checked {len(connections)} gate-input connections."
    # Finish the function call or grouped expression begun above.
    )


# Run the drawing only when this file is invoked directly.
if __name__ == "__main__":
    # Build and save the complete checked schematic.
    main()
