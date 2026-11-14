"""Compare deductive and serial detection on identical seeded c432 patterns."""

import hashlib
import json
import platform
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

from validate_faults import source_hashes

from dft_effectiveness import detect_faults, detect_faults_serial, fault_universe, read_bench


# Measure both algorithms on the same inputs while requiring identical complete labels.
def main():
    # Locate all input and result files relative to the repository.
    root = Path(__file__).resolve().parents[1]
    # Use the same unchanged c432 benchmark as the existing pilot.
    source = root / "data/raw/c432.bench"
    # Load the validated combinational circuit before timing either algorithm.
    circuit = read_bench(source)
    # Use the pilot seed so these patterns form a reproducible prefix of the candidate pool.
    seed = 20261109
    # Keep the timing study short enough to rerun while still evaluating many varied patterns.
    count = 256
    # Repeat both algorithms to report a median rather than relying on one timing observation.
    repeats = 3
    # Isolate input generation from any other random choices in the process.
    rng = random.Random(seed)
    # Generate the same bit order and candidate distribution used by the pilot.
    patterns = [tuple(rng.randrange(2) for _ in circuit.inputs) for _ in range(count)]
    # Resolve the immutable fault universe before timing either algorithm.
    universe = fault_universe(circuit)
    # Associate readable report names with the two implementations of the same API.
    engines = {"deductive": detect_faults, "serial": detect_faults_serial}
    # Perform one untimed call per algorithm to exclude first-call setup from warm measurements.
    for function in engines.values():
        # Evaluate the same first pattern for both warm-up calls.
        function(circuit, patterns[0])
    # Keep each repetition's elapsed seconds for transparent timing summaries.
    timings = {name: [] for name in engines}
    # Keep the expected complete label sets from the first measured execution.
    expected = None
    # Count exact per-pattern set comparisons, separately from timed detector work.
    equality_checks = 0
    # Run paired repetitions so both methods experience the same current environment.
    for repeat in range(repeats):
        # Alternate algorithm order to reduce a consistent first/second ordering bias.
        order = ("deductive", "serial") if repeat % 2 == 0 else ("serial", "deductive")
        # Time each method on the entire fixed pattern batch.
        for name in order:
            # Choose the corresponding detector without changing any input patterns.
            function = engines[name]
            # Start timing just before the batch of public detection calls.
            start = perf_counter()
            # Retain every returned full detection set, including empty sets if any occur.
            labels = [function(circuit, pattern) for pattern in patterns]
            # Stop before equality verification or JSON serialization is performed.
            elapsed = perf_counter() - start
            # Preserve the raw measurement for this method and repetition.
            timings[name].append(elapsed)
            # Use the first batch as a reference for all subsequent batch comparisons.
            if expected is None:
                # Store complete sets so equality cannot be satisfied by matching counts alone.
                expected = labels
            # Compare the complete fault identities after each subsequent timed batch.
            else:
                # Fail the benchmark rather than reporting speed with inconsistent labels.
                if labels != expected:
                    # Direct attention to the implementation disagreement before using timings.
                    raise AssertionError(f"{name} detection sets differ from the other runs.")
                # Record how many individual candidate sets were verified this time.
                equality_checks += len(labels)
            # Report progress without including terminal output in the timed interval.
            print(f"Run {repeat + 1}/{repeats}: {name} {elapsed:.4f} s", flush=True)
    # Convert the common label sets into deterministic identifiers for reproducibility.
    identifiers = [sorted(fault.id for fault in faults) for faults in expected]
    # Summarize repeated timings using the median to reduce sensitivity to brief interruptions.
    medians = {name: statistics.median(values) for name, values in timings.items()}
    # Record the workload, measurement boundary, equality checks, and observed ratio.
    report = {
        # Identify the circuit used in this timing experiment.
        "circuit": circuit.name,
        # Bind the workload to the exact benchmark bytes.
        "netlist_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        # Bind the algorithms to the exact currently validated simulation source files.
        "source_sha256": source_hashes(root),
        # Include this timing harness's fingerprint so the measurement procedure is traceable.
        "benchmark_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        # Record the interpreter version relevant to Python implementation performance.
        "python": sys.version.split()[0],
        # Record the operating system and architecture without exposing host-specific details.
        "platform": f"{platform.system()} {platform.machine()}",
        # State exactly how many input patterns each timed repetition processed.
        "patterns_per_run": count,
        # Record the generator seed shared with the beginning of the pilot pool.
        "pattern_seed": seed,
        # State the complete uncollapsed fault universe size for this workload.
        "fault_count": len(universe),
        # Record how many measured runs contributed to each method's median.
        "repeats_per_engine": repeats,
        # Preserve raw timing observations instead of publishing only the ratio.
        "seconds_by_run": timings,
        # Include each algorithm's median batch duration.
        "median_seconds": medians,
        # Describe the measured serial-to-deductive runtime ratio for this workload only.
        "serial_over_deductive_ratio": medians["serial"] / medians["deductive"],
        # Record successful full-set comparisons across the repeated executions.
        "exact_pattern_set_comparisons": equality_checks,
        # Any mismatch aborts above, so a written successful report has zero mismatches.
        "mismatch_count": 0,
        # Fingerprint the common deterministic label sets, excluding variable runtimes.
        "detection_sets_sha256": hashlib.sha256(json.dumps(identifiers).encode()).hexdigest(),
        # State costs excluded from the timed detector batch to avoid overstating applicability.
        "timing_scope": "Warm public detector calls, including healthy logic and full sets; excludes parsing, initial universe enumeration, verification, and I/O.",
        # Keep simulator implementation gains separate from any future ML-ranking benefit.
        "limitations": "Three runs on 256 c432 patterns in one environment; not a universal speedup or an ML benefit measurement.",
        # Finish the compact timing and equivalence report.
    }
    # Save only the small report, not all repeated label sets, in the versioned results directory.
    (root / "results/c432_simulator_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    # Show the observed ratio alongside the exact workload rather than promising a general result.
    print(
        # Supply this readable text, inserting calculated values where braces appear.
        f"Median serial/deductive ratio: {report['serial_over_deductive_ratio']:.2f}x on {count} patterns."
    # Close the function arguments or grouped expression begun above.
    )


# Run the timing experiment only when this module is launched as a script.
if __name__ == "__main__":
    # Start the paired runtime and complete-label comparison.
    main()
