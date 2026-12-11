"""Rank published c1908 pools and verify selected patterns with the deductive simulator."""

import json
import random
from functools import lru_cache
from hashlib import sha256
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from dft_effectiveness import detect_faults, fault_universe, read_bench
from dft_effectiveness.features import FeatureExtractor
from dft_effectiveness.frozen_ranking import feature_matrix, load_frozen, scores
from dft_effectiveness.ranking import generate_patterns, ranked_order

# Locate the committed netlist, protocol, models and evidence in this checkout.
ROOT = Path(__file__).resolve().parents[2]
# Read selection rules without opening any candidate labels or reference frequencies.
_PROTOCOL = json.loads((ROOT / "configs/c1908_final_v1.json").read_text())
# Offer exactly the five published held-out candidate pools.
POOL_SEEDS = tuple(_PROTOCOL["candidate_generator"]["seeds"])
# Reuse the eight budgets at which the report recorded comparisons.
BUDGETS = tuple(_PROTOCOL["metrics"]["budgets"])
# Retain the protocol's identifiers for model loading and matching results.
METHODS = tuple(_PROTOCOL["methods"])
# Each method orders all candidates before the user chooses a prefix to inspect.
_POOL_SIZE = _PROTOCOL["candidate_generator"]["patterns_per_pool"]


# Cache the immutable parsed benchmark across interactions and sessions.
@lru_cache(maxsize=1)
# Load the same gates and input declaration order used by the held-out experiment.
def _circuit():
    # Use the benchmark filename recorded in the published protocol.
    path = ROOT / "data/raw/c1908.bench"
    # Compare raw bytes with the source checksum before applying its reference data.
    expected = (ROOT / "data/raw/SHA256SUMS.c1908").read_text().split()[0]
    # A changed netlist would invalidate the pool widths, model inputs and rare-fault map.
    if sha256(path.read_bytes()).hexdigest() != expected:
        # Explain the mismatch before presenting a verified count for a different circuit.
        raise ValueError("The c1908 netlist differs from its published checksum.")
    # Parse the validated file using the same loader as the study.
    return read_bench(path)


# Keep one topology for interactive single-pattern feature inspection.
@lru_cache(maxsize=1)
# Prepare the extractor once so each selection needs just one healthy simulation.
def _extractor():
    # Use the same feature schema as the frozen classifier.
    return FeatureExtractor(_circuit())


# Return the named, label-independent features for the selected candidate.
def pattern_features(input_bits: str) -> dict[str, float]:
    # Accept only an exact bit string in the benchmark's declared input order.
    if len(input_bits) != len(_circuit().inputs) or set(input_bits) - {"0", "1"}:
        # Explain the binary-vector requirement before trying numeric conversion.
        raise ValueError("Supply one binary digit per c1908 primary input.")
    # Convert individual digits so the simulator retains leading zeros and input order.
    return _extractor().extract(tuple(map(int, input_bits)))


# Admit only seeds that identify a published pool shared by all five ranking methods.
def _check_seed(seed):
    # Reject fractional or textual inputs before using a seed as a cache key.
    if not isinstance(seed, Integral) or seed not in POOL_SEEDS:
        # Explain which candidate populations this demo can regenerate.
        raise ValueError(f"Choose one of the published pool seeds: {POOL_SEEDS}.")


# Keep the small generated candidate populations available for inspection and verification.
@lru_cache(maxsize=len(POOL_SEEDS))
# Regenerate immutable input vectors in the original zero-based candidate ID order.
def _patterns(seed):
    # Use the project's exact generator rather than a new random-number implementation.
    return tuple(generate_patterns(len(_circuit().inputs), _POOL_SIZE, seed))


# Reproduce the frozen farthest-first Hamming rule using packed c1908 input vectors.
def _diversity_order(patterns):
    # Shuffle indices once to set the first choice and every equal-distance tie.
    priority = list(range(len(patterns)))
    # Use the original experiment's tie seed independently of candidate generation.
    random.Random(_PROTOCOL["tie_seed"]).shuffle(priority)
    # Treat each 33-bit vector as one integer, preserving pairwise Hamming distances.
    packed = np.array([int("".join(map(str, patterns[i])), 2) for i in priority], dtype=np.uint64)
    # Give every candidate an initial distance above the largest possible real distance.
    nearest = np.full(len(patterns), len(patterns[0]) + 1)
    # Start with the first item in the fixed shuffle.
    chosen = 0
    # Retain the original pool position of every selected candidate.
    order = []
    # Visit every position, including any candidate whose bits duplicate an earlier one.
    for _ in priority:
        # Map the selection back to the candidate's original ID.
        order.append(priority[chosen])
        # Exclude the selected position from future maximum-distance choices.
        nearest[chosen] = -1
        # XOR marks each differing bit, and a population count gives the Hamming distance.
        distances = np.bitwise_count(packed ^ packed[chosen])
        # Compare every remaining vector with its closest selection so far.
        np.minimum(nearest, distances, out=nearest)
        # NumPy's first maximum follows the fixed tie priority.
        chosen = int(nearest.argmax())
    # Return the full pool so several budgets can share one ranking.
    return order


# Save only label-independent rankings for the twenty-five circuit-pool/method combinations.
@lru_cache(maxsize=len(POOL_SEEDS) * len(METHODS))
# Compute a complete ordered table before verification has access to any detections.
def _ranking(seed, method):
    # Keep the original candidate order for scoring and reproducible identities.
    patterns = _patterns(seed)
    # Both baselines lack a numerical model prediction.
    values = [None] * len(patterns)
    # The published random baseline with recorded wall times uses shuffle seed zero.
    if method == "random":
        # Enumerate every candidate exactly once before shuffling.
        order = list(range(len(patterns)))
        # Keep this independent from the seed that generated the input patterns.
        random.Random(0).shuffle(order)
    # Rank by distance from previously selected inputs when the user chooses diversity.
    elif method == "diversity":
        # Compute the frozen sequence using input bits alone.
        order = _diversity_order(patterns)
    # The learned methods share feature extraction, full-precision scoring and tie handling.
    else:
        # Restore the fitted model after its schema and artifact digest have been checked.
        model, mode, tie_seed = load_frozen(ROOT / "results/c1908_freeze_v1", method)
        # Construct exactly the features consumed by this fitted pipeline.
        matrix = feature_matrix(mode, _circuit(), patterns)
        # Score every candidate once without reading fault labels or the reference map.
        values = scores(model, method, matrix)
        # Resolve equal model scores with the same priority as the original evaluation.
        order = ranked_order(values, tie_seed)
    # Preserve vector width and keep model scores aligned with their original candidates.
    rows = [(k, i, "".join(map(str, patterns[i])), values[i]) for k, i in enumerate(order, 1)]
    # Store the full table privately and hand callers isolated prefix copies.
    return pd.DataFrame(rows, columns=["rank", "pattern_id", "inputs", "score"])


# Return the requested prefix before any selected pattern has been fault-simulated.
def rank_patterns(seed, method, budget):
    # Reject unregistered populations before creating cache entries.
    _check_seed(seed)
    # Disallow model filenames, scratch experiments and methods outside the original protocol.
    if method not in METHODS:
        # Include all available method keys so a caller can correct its input.
        raise ValueError(f"Choose a published ranking method: {METHODS}.")
    # Accept any whole prefix for live exploration, even between recorded checkpoints.
    if isinstance(budget, bool) or not isinstance(budget, Integral) or not 1 <= budget <= _POOL_SIZE:
        # Prevent empty, oversized or fractional traces.
        raise ValueError(f"Choose a whole pattern budget from 1 to {_POOL_SIZE}.")
    # Copy the selected rows so callers cannot alter the cached ranking.
    return _ranking(int(seed), method).iloc[:budget].copy()


# Retain the checked-in comparison data separately from all blind ranking functions.
@lru_cache(maxsize=1)
# Read the original timing and reference observations without running a new study.
def recorded_summary():
    # The committed summary lets this demo work without ignored bulk matrices.
    return json.loads((ROOT / "results/c1908_final_summary.json").read_text())


# Keep evaluator-only fault membership outside the scored pattern table.
@lru_cache(maxsize=1)
# Bind the published independent-reference counts to their stable fault identities.
def _rare_faults():
    # Read the sorted counts only when an evaluation requires the independent rare set.
    counts = recorded_summary()["reference"]["counts_in_sorted_fault_id_order"]
    # Use the collection order recorded by the scorer's independent evaluator.
    ordered = sorted(fault_universe(_circuit()), key=lambda fault: fault.id)
    # Interpret rarity using both inclusive bounds in the final protocol.
    low, high = _PROTOCOL["reference"]["primary_observations"]
    # Pair counts and faults exactly, raising an error for incompatible universe sizes.
    return frozenset(f for f, n in zip(ordered, counts, strict=True) if low <= n <= high)


# Re-run the deductive detector and accumulate distinct faults for this selected prefix.
def verify_patterns(seed, method, budget):
    # Obtain the same blind ranking the user can inspect before seeing results.
    frame = rank_patterns(seed, method, budget)
    # Fetch the candidate vectors by original ID to preserve every leading zero.
    patterns = _patterns(int(seed))
    # Retrieve the independent rare set only after the order has been fixed.
    rare = _rare_faults()
    # Keep cumulative fault identities local to this request.
    seen = set()
    # Start the rare-subset count at zero for the empty prefix.
    cumulative_rare = 0
    # Append one aligned measurement record per ranked candidate.
    observations = []
    # Simulate exactly the selected prefix without cross-pattern fault dropping.
    for candidate in frame["pattern_id"]:
        # Obtain the full detected set from a fresh call to the project's simulator.
        detected = detect_faults(_circuit(), patterns[candidate])
        # Count a repeated fault only on the first pattern that reveals it.
        new = detected - seen
        # Intersect new discoveries with the independent rare reference.
        new_rare = len(new & rare)
        # Keep every distinct fault already observed in this prefix.
        seen.update(new)
        # Add only previously unobserved rare faults to the cumulative rare count.
        cumulative_rare += new_rare
        # Store complete, incremental and cumulative values separately for export.
        observations.append((len(detected), len(new), new_rare, len(seen), cumulative_rare))
    # Name the verification columns explicitly so predictions and observations stay distinguishable.
    names = ["detected", "new_total", "new_rare", "cumulative_total", "cumulative_rare"]
    # Attach the verified measurements to the independent copy of the ordered candidates.
    frame[names] = pd.DataFrame(observations, columns=names, index=frame.index)
    # Return one complete row per simulated input.
    return frame


# Look up measured comparison methods and the untimed thirty-order random mean.
def recorded_comparison(seed, budget):
    # Prevent a seed for another experiment from selecting a report section accidentally.
    _check_seed(seed)
    # Intermediate prefixes have live observations only, with no published comparison.
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget not in BUDGETS:
        # Identify the actual saved budgets instead of inventing interpolated measurements.
        raise ValueError(f"Choose a recorded pattern budget: {BUDGETS}.")
    # Retrieve the primary independently defined rarity threshold from the frozen protocol.
    cutoff = str(_PROTOCOL["reference"]["primary_observations"][1])
    # Match pool identity and rarity definition before looking up counts or times.
    pool = recorded_summary()["pools"][str(seed)]["thresholds"][cutoff]
    # Collect each measured method's counts and its own wall time.
    rows = []
    # Follow the frozen protocol order, including the specifically timed random seed.
    for method in METHODS:
        # Retrieve one checkpoint for this selector and exactly the requested pool.
        value = pool["methods"][method]["budgets"][str(budget)]
        # The first timing element is wall time; the second is process CPU time.
        rows.append((method, value["total"], value["rare"], value["seconds"][0]))
    # Read the distribution of random orderings separately from timed random seed zero.
    baseline = pool["random_30"]["budgets"][str(budget)]
    # Leave wall time missing since those thirty random orders were not individually timed.
    rows.append(("random_30", baseline["total"]["mean"], baseline["rare"]["mean"], None))
    # Keep protocol identifiers so the frontend can choose human-readable labels.
    return pd.DataFrame(rows, columns=["method", "total", "rare", "wall_seconds"])


# Collect the five-pool engineering comparison separately from single-pool checkpoints.
def recorded_runtime_table() -> pd.DataFrame:
    """Report recorded five-pool means at 95% of each pool's achievable total coverage."""
    # Each aggregate uses the first crossing and the median of three wall times per pool.
    aggregate = recorded_summary()["aggregate"]
    # Keep the five timed methods in the published protocol order.
    rows = []
    # Use each method's own crossing, elapsed time and decision before display rounding.
    for method in METHODS:
        # Retrieve the measurements for the prespecified pool-relative target.
        measured = aggregate[method]["engineering_95"]
        # Retain units and denominators in the displayed column names.
        row = {
            # The interface labels this key consistently with the ranking dropdown.
            "Method": method,
            # Average the five integer first-crossing counts.
            "Mean patterns": measured["mean_patterns"],
            # Show measured deployment time in seconds as in the published report.
            "Mean wall time (s)": round(measured["mean_wall_seconds"], 3),
            # Compare the five-pool mean pattern count with timed random seed zero.
            "Fewer patterns (%)": round(100 * measured["pattern_reduction_fraction"], 1),
            # Positive savings indicate a shorter wall time than timed random seed zero.
            "Wall time saved (s)": round(measured["wall_seconds_saved"], 3),
            # Use the recorded engineering decision at full measurement precision.
            "Meets criterion": "Yes" if measured["passes"] else "No",
        # Finish the row for the current method.
        }
        # Add this method's result to the table.
        rows.append(row)
    # Return numeric columns for display alongside the recorded yes/no decisions.
    return pd.DataFrame(rows)
