"""Generate a reproducible feature table without reading or calculating fault labels."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

from dft_effectiveness.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    PATTERN_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
    FeatureExtractor,
)
from dft_effectiveness.netlist import read_bench


# Generate the exact candidate distribution used by the original pilot, independently of labels.
def seeded_patterns(input_count: int, count: int, seed: int) -> list[tuple[int, ...]]:
    # Reject an empty candidate request instead of writing an ambiguous empty dataset.
    if count <= 0 or input_count <= 0:
        # Require a positive number of inputs and candidate records.
        raise ValueError("Input count and candidate count must both be positive.")
    # Isolate this candidate generator from global random state and later analysis code.
    rng = random.Random(seed)
    # Retain every generated vector, including duplicates if the generator produces them.
    return [tuple(rng.randrange(2) for _ in range(input_count)) for _ in range(count)]


# Build the numeric dataset, candidate metadata, and a small reproducibility summary.
def main() -> None:
    # Find the project independently of the shell's current directory.
    root = Path(__file__).resolve().parents[1]
    # Provide a small command-line interface for other development circuits and test fixtures.
    parser = argparse.ArgumentParser(description=__doc__)
    # Default to the existing first development circuit.
    parser.add_argument("--bench", type=Path, default=root / "data/raw/c432.bench")
    # Keep the original pilot's candidate count unless the caller explicitly chooses another.
    parser.add_argument("--count", type=int, default=1000)
    # Keep the original pilot's seed so IDs and input vectors align without consulting labels.
    parser.add_argument("--seed", type=int, default=20261109)
    # Write bulk feature rows to the existing ignored processed-data directory by default.
    parser.add_argument("--output-dir", type=Path, default=root / "data/processed")
    # Permit a separate small-summary path for temporary fixtures and reproducibility checks.
    parser.add_argument("--summary", type=Path)
    # Read the selected input and output settings from the shell arguments.
    args = parser.parse_args()
    # Require a positive population before any output files are created.
    if args.count <= 0:
        # Explain the invalid argument using the command-line parser's normal error message.
        parser.error("--count must be positive")
    # Resolve the actual benchmark path before recording its source bytes.
    source = args.bench.resolve()
    # Fingerprint the original circuit description without modifying it.
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    # Load the committed checksum declarations for original project benchmarks.
    known_hashes = dict(
        # Supply the next value or argument in the operation begun above.
        line.split()[::-1] for line in (root / "data/raw/SHA256SUMS").read_text().splitlines()
    # Close the function arguments or grouped expression begun above.
    )
    # Apply the provenance guard only to known original files in the project's raw directory.
    if source.parent == (root / "data/raw").resolve():
        # Look up the expected checksum under its repository-relative source name.
        expected = known_hashes.get(f"data/raw/{source.name}")
        # Reject changes to a recorded original benchmark before extracting any features.
        if expected is not None and source_digest != expected:
            # Require source review rather than silently accepting different benchmark bytes.
            raise ValueError("Benchmark checksum differs from the recorded original source.")
    # Parse the combinational netlist before measuring feature-extraction costs.
    circuit = read_bench(source)
    # Regenerate candidates solely from the input width, population size, and seed.
    patterns = seeded_patterns(len(circuit.inputs), args.count, args.seed)
    # Measure the one-time topology preparation separately from per-pattern work.
    start = perf_counter()
    # Precompute depths, fanout, structural context, and fixed signal groups.
    extractor = FeatureExtractor(circuit)
    # Stop the preparation timer before any healthy pattern is simulated.
    preparation_seconds = perf_counter() - start
    # Retain every feature record in its original candidate order.
    rows = []
    # Keep runtime observations out of the model-input table.
    durations = []
    # Process the complete pool without consulting fault labels or discarding duplicates.
    for pattern_id, bits in enumerate(patterns):
        # Time one public feature extraction, including its healthy simulation.
        start = perf_counter()
        # Pass only the input pattern into the circuit's prepared extractor.
        features = extractor.extract(bits)
        # Record feature time separately from metadata assembly and serialization.
        durations.append(perf_counter() - start)
        # Require the exact numeric schema so downstream columns cannot silently drift.
        if tuple(features) != FEATURE_NAMES or not all(math.isfinite(v) for v in features.values()):
            # Reject missing, reordered, nonfinite, or unexpected features.
            raise ValueError("Feature record does not match the finite versioned schema.")
        # Preserve raw bits and candidate identity as metadata, outside the numeric whitelist.
        rows.append({"pattern_id": pattern_id, "inputs": "".join(map(str, bits)), **features})
    # Create the destination directory only after the source and records have been validated.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Choose a predictable per-circuit filename for the regenerable table.
    destination = args.output_dir / f"{circuit.name}_features.csv"
    # Fix the complete CSV layout with metadata first and numeric features following it.
    columns = ("pattern_id", "inputs") + FEATURE_NAMES
    # Open text output with explicit newline handling for portable CSV bytes.
    with destination.open("w", encoding="utf-8", newline="") as handle:
        # Use a fixed line ending and explicit field order for stable cross-run fingerprints.
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        # Write column names so a reader can select the exact numeric whitelist.
        writer.writeheader()
        # Preserve all rows, including those representing repeated input vectors.
        writer.writerows(rows)
    # Keep descriptive per-column measurements separate from the raw features themselves.
    summaries = {}
    # Inspect each numeric column without fitting a scaler or selecting a training feature subset.
    for name in FEATURE_NAMES:
        # Collect this column's raw numeric values across the current exploratory candidate pool.
        values = [row[name] for row in rows]
        # Record whether the column varies, along with a readable range and average.
        summaries[name] = {
            # Record the smallest feature value observed in the candidate pool.
            "minimum": min(values),
            # Record the largest feature value observed in the candidate pool.
            "maximum": max(values),
            # Record the ordinary average without using it to transform any feature.
            "mean": statistics.fmean(values),
            # Count distinct numeric values; one identifies a constant column.
            "unique_values": len(set(values)),
        # Finish the named collection of fields begun above.
        }
    # Hash source files that can affect feature values, independently of fault-simulator code.
    source_files = (
        # Include the implementation of the numeric feature definitions.
        "src/dft_effectiveness/features.py",
        # Include the parser that determines the circuit's signals, gates, and ports.
        "src/dft_effectiveness/netlist.py",
        # Include the healthy logic evaluator that supplies the binary signal values.
        "src/dft_effectiveness/simulation.py",
        # Include this candidate generator, serializer, and report writer.
        "scripts/extract_features.py",
    # Close the function arguments or grouped expression begun above.
    )
    # Record ordered candidate identities so future label joins can verify the actual bit vectors.
    candidate_records = [{"pattern_id": row["pattern_id"], "inputs": row["inputs"]} for row in rows]
    # Serialize candidate metadata deterministically, without any labels or measured runtimes.
    candidate_bytes = json.dumps(candidate_records, sort_keys=True).encode()
    # Summarize schema, provenance, runtime, and observed feature variation in one small artifact.
    report = {
        # Version both the feature definitions and their fixed column order.
        "schema_version": FEATURE_SCHEMA_VERSION,
        # Identify the source circuit as metadata rather than a numeric model feature.
        "circuit": circuit.name,
        # Record the exact original source netlist fingerprint.
        "netlist_sha256": source_digest,
        # Preserve the input declaration order used to interpret every recorded bit string.
        "input_order": list(circuit.inputs),
        # Preserve the observation-port order for interpreting the output-group features.
        "output_order": list(circuit.outputs),
        # Record every candidate, not just distinct patterns.
        "candidate_count": len(rows),
        # Make the independently generated candidate pool reproducible.
        "candidate_seed": args.seed,
        # Describe the generator precisely enough to reproduce its sequence.
        "generator": "Python random.Random(seed).randrange(2), input declaration order",
        # Expose any repeated patterns without deleting them.
        "unique_patterns": len(set(patterns)),
        # Fingerprint all ordered IDs and bit strings for safe later joins.
        "candidates_sha256": hashlib.sha256(candidate_bytes).hexdigest(),
        # State the numeric feature width independently of CSV metadata columns.
        "feature_count": len(FEATURE_NAMES),
        # Supply the whitelist that downstream model code must use to form X.
        "feature_names": list(FEATURE_NAMES),
        # Separate descriptive identifiers and raw vectors from the model-input whitelist.
        "metadata_columns": ["pattern_id", "inputs"],
        # Identify topology columns that cannot distinguish patterns within the same circuit.
        "static_feature_names": list(STATIC_FEATURE_NAMES),
        # Identify columns that can vary with a candidate's healthy logic values.
        "pattern_feature_names": list(PATTERN_FEATURE_NAMES),
        # Diagnose constant columns without deleting them or fitting feature selection on this pool.
        "constant_columns": [
            # List every feature whose values are identical across the current pool.
            name for name in FEATURE_NAMES if summaries[name]["unique_values"] == 1
        # Finish the ordered collection of entries begun above.
        ],
        # Save label-free range and variation statistics for notebook inspection.
        "column_statistics": summaries,
        # Bind all feature calculations and dataset-generation logic to their source bytes.
        "source_sha256": {
            # Associate each source path with a fingerprint of its actual bytes.
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_files
        # Finish the named collection of fields begun above.
        },
        # Fingerprint the entire deterministic CSV, excluding runtime measurements kept in this report.
        "feature_csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        # Record the interpreter version relevant to reproduction and timing.
        "python": sys.version.split()[0],
        # Report one-time topology preparation separately from repeated candidate work.
        "topology_preparation_seconds": preparation_seconds,
        # Report the total measured time spent inside feature extraction for all candidates.
        "feature_extraction_seconds": sum(durations),
        # Describe a typical per-candidate feature cost without treating timing as a feature.
        "median_pattern_seconds": statistics.median(durations),
        # State which work is included so later model-runtime accounting remains honest.
        "timing_scope": "FeatureExtractor.extract calls, including healthy simulation; excludes parsing, candidate generation, separately reported topology preparation, diagnostics, and file I/O.",
        # Document the intended data boundary for future training code.
        "feature_inputs": "Circuit structure and the current primary-input vector only; no fault labels, fault lists, or population-fitted statistics.",
        # Limit the interpretation of these descriptive results to the work actually performed.
        "limitations": "No model, split, scaling, feature selection, rare-fault label, or predictive-quality evaluation. Pool statistics are descriptive; fit learned transforms on training data only.",
        # Finish the reproducibility and feature-diagnostic report.
    }
    # Choose the standard small-summary path unless a test or caller supplied a different one.
    summary_path = args.summary or root / f"results/{circuit.name}_feature_summary.json"
    # Ensure the summary destination exists without touching any label files.
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    # Save inspectable schema and provenance next to the existing small experiment reports.
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    # Save the same metadata beside the ignored bulk feature dataset for later consumers.
    metadata_path = destination.with_name(f"{circuit.name}_features_metadata.json")
    # Keep the feature table self-describing without adding labels to its numeric columns.
    metadata_path.write_text(json.dumps(report, indent=2) + "\n")
    # Summarize completion and the measured extraction cost for command-line and notebook users.
    print(f"Saved {len(rows)} rows with {len(FEATURE_NAMES)} numeric features to {destination}.")
    # Make the separation between constant topology context and candidate variation visible.
    print(
        # Supply this readable text, inserting calculated values where braces appear.
        f"{len(report['constant_columns'])} constant columns; extraction took {sum(durations):.4f} s."
    # Close the function arguments or grouped expression begun above.
    )


# Execute dataset generation only when this file is launched directly.
if __name__ == "__main__":
    # Generate features independently of any fault-simulation or training pipeline.
    main()
