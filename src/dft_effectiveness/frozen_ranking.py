"""Prepare a frozen schema and score new inputs without fault labels or refitting."""

import json
from hashlib import sha256

import joblib
import numpy as np

from dft_effectiveness.features import FEATURE_NAMES
from dft_effectiveness.ranking import extract_matrix, ranked_order


# Return the exact ordered model inputs for either development-tested representation.
def columns(mode):
    # Input one-fraction is the only primary-input statistic in the shared schema.
    if mode == "input":
        # Keep one column across all supported circuit widths.
        return ["input_one_fraction"]
    # All original structural and fault-free measurements are available in full mode.
    if mode == "full":
        # Copy the whitelist so callers cannot change the shared schema.
        return list(FEATURE_NAMES)
    # Refuse a schema name that has never been trained or validated.
    raise ValueError(f"Unknown feature mode: {mode}")


# Build only the features that the requested pipeline consumes.
def feature_matrix(mode, circuit, patterns):
    # The input-only path needs only the declared width and the primary-input bits.
    if mode == "input":
        # Preserve the row order and reject ragged candidate vectors.
        bits = np.asarray(patterns)
        # Apply the same binary-width contract as the healthy feature extractor.
        if bits.ndim != 2 or bits.shape[1] != len(circuit.inputs) or not np.all((bits == 0) | (bits == 1)):
            # Prevent malformed vectors from silently producing plausible feature values.
            raise ValueError("Expected a matrix of binary patterns in primary-input order")
        # Average each vector separately, retaining a two-dimensional one-column matrix.
        return bits.mean(axis=1, keepdims=True)
    # Reject any mode outside the versioned schema before doing healthy simulation.
    columns(mode)
    # Extract the original 35 columns in their canonical order.
    return extract_matrix(circuit, patterns)[0]


# Return raw fraction estimates or positive-class scores for descending ranking.
def scores(model, method, matrix):
    # The class-balanced logistic model ranks the probability column for a rare hit.
    if method == "rare_logistic":
        # The frozen binary classifier uses classes zero and one in that order.
        return model.predict_proba(matrix)[:, 1]
    # Ridge and tree return their raw, unrounded per-pattern fractions.
    return model.predict(matrix)


# Load a model from the trusted, versioned local freeze and validate its exact bytes.
def load_frozen(directory, method):
    # Read the manifest committed alongside the three fitted sklearn pipelines.
    manifest = json.loads((directory / "manifest.json").read_text())
    # Resolve the method solely through its manifest entry.
    entry = manifest["models"][method]
    # Locate the compressed, fitted pipeline inside this trusted release.
    path = directory / entry["file"]
    # Check the artifact digest and exact feature order before loading a fitted object.
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"] or columns(entry["mode"]) != entry["columns"]:
        # Changed bytes or schema invalidate the frozen experiment.
        raise ValueError(f"Frozen model or schema mismatch: {method}")
    # Return the fitted pipeline and the information needed for deployment.
    return joblib.load(path), entry["mode"], manifest["tie_seed"]


# Rank a candidate pool using exactly the fitted transforms, features and tie priority.
def frozen_order(directory, method, circuit, patterns):
    # Verify and restore the trusted local pipeline without accessing candidate labels.
    model, mode, seed = load_frozen(directory, method)
    # Score the supplied candidates in their original row order.
    values = scores(model, method, feature_matrix(mode, circuit, patterns))
    # Resolve ties using only the recorded seed.
    return ranked_order(values, seed)
