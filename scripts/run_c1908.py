"""Collect the frozen c1908 rankings, evaluator labels and actual timed detector replays."""

import argparse
import platform
from operator import index
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import run_ranking_experiment as ranking
import sklearn
import validate_c1908 as validation
from run_diversity_fraction import diverse_indices
from threadpoolctl import threadpool_limits
from validate_faults import source_hashes

from dft_effectiveness import detect_faults, fault_universe
from dft_effectiveness.features import FEATURE_NAMES, FeatureExtractor
from dft_effectiveness.frozen_ranking import feature_matrix, frozen_order, load_frozen, scores
from dft_effectiveness.ranking import generate_patterns, ranked_order

# Locate all inputs in the checkout containing the validated simulator.
ROOT = validation.ROOT
# This tracked bundle was published before the final circuit was acquired.
BUNDLE = ROOT / "results/c1908_freeze_v1"
# Keep large per-vector evidence in the existing ignored data tree.
BULK = ROOT / "data/processed/c1908_final_v1"
# Pin the manifest bytes from the verified pre-unsealing Git commit.
MANIFEST_HASH = "edaa0fd39c5bbbde5fb28b3539abcb72c4106eb23b51907eaf2f30615ec1df16"


# Time a single real deployment operation on both clocks, outside result checking and file I/O.
def measured(operation, *args):
    # Capture process CPU time as well as elapsed wall time on this host.
    wall, cpu = perf_counter(), process_time()
    # Execute the original operation and preserve its complete result.
    value = operation(*args)
    # Every raw pair uses wall seconds followed by CPU seconds.
    return value, [perf_counter() - wall, process_time() - cpu]


# Check the release, its dependencies and the exact independent circuit evidence.
def inputs():
    # Refuse to use a different fitted release even if it has its own internally valid hashes.
    if ranking.file_hash(BUNDLE / "manifest.json") != MANIFEST_HASH:
        # Reject any post-unsealing substitution of parameters or sources.
        raise ValueError("Wrong pre-unsealing manifest")
    # Verify all source, model and protocol evidence before reading candidate data.
    manifest = ranking.read_json(BUNDLE / "manifest.json")
    # Include the measured development diagnostics in the lineage check.
    paths = manifest["source_sha256"] | {"results/c1908_freeze_v1/development.json": manifest["development_sha256"]}
    # Check raw bytes of every source used to train or select the models.
    for path, expected in paths.items():
        # Stop if paths point to a modified experiment.
        if ranking.file_hash(ROOT / path) != expected:
            # Name the differing evidence in the failure.
            raise ValueError(f"Frozen dependency changed: {path}")
    # Load the immutable test rules and verified fitted pipelines.
    cfg = ranking.read_json(ROOT / manifest["protocol"])
    # Each load checks the model digest and exact feature-column order.
    models = {m: load_frozen(BUNDLE, m) for m in manifest["models"]}
    # Check the raw final-circuit bytes against the new acquisition manifest.
    circuit = validation.checked_circuit()
    # Read the independently successful sampled reference report.
    report = ranking.read_json(validation.REPORT)
    # Check both simulators, the translator and the underlying BENCH checksum.
    ranking.check_report(report, ranking.file_hash(validation.NETLIST), source_hashes(ROOT))
    # Regenerate the reserved validation vectors and stable fault identity dictionary.
    reserved = validation.validation_bits(len(circuit.inputs), cfg["validation"])
    # Require an exact match on fault identities, input vectors and expected comparison counts.
    ids = sorted(f.id for f in fault_universe(circuit))
    # Bind the validation report to the planned sample and the entire uncollapsed fault set.
    if set(ids) != set(report["fault_ids"]) or report["patterns"] != [r["inputs"] for r in ranking.identities(reserved)]:
        # Reject a validation record from another universe or collection of patterns.
        raise ValueError("Wrong validated fault universe or input sample")
    # Include the healthy vector beside each fault on each validation input.
    if report["output_vectors_compared"] != (len(ids) + 1) * len(reserved):
        # Incomplete reference coverage of validation modes invalidates the run.
        raise ValueError("Incomplete independent comparison")
    # Keep learned models and label-free ordering inputs separate from future observations.
    return cfg, models, circuit, ids, reserved


# Enforce the frozen no-collision rule without deleting or replacing any vector.
def reserve(occupied, bits):
    # Test exact input identities within the new pool and across every earlier population.
    if len(set(bits)) != len(bits) or not occupied.isdisjoint(bits):
        # Stop as required rather than changing seeds or quietly filtering data.
        raise ValueError("Frozen input pool collision; retain original seeds and disclose")
    # Mark the entire new partition as unavailable to later pools.
    occupied.update(bits)


# Generate the exact fixed uniform candidate population for a single pool seed.
def candidates(circuit, cfg, seed):
    # Use the same implementation and declaration order as the development studies.
    return generate_patterns(len(circuit.inputs), cfg["candidate_generator"]["patterns_per_pool"], seed)


# Assemble the full frozen matrix from an already prepared topology object.
def healthy_matrix(extractor, bits):
    # Use the same feature whitelist, numeric dtype and row order as the frozen extractor.
    records = [extractor.extract(row) for row in bits]
    # Keep metadata, observed faults and reference frequencies out of all numeric inputs.
    matrix = np.asarray([[row[name] for name in FEATURE_NAMES] for row in records], dtype=float)
    # Preserve the deployed finite-value check.
    if not np.isfinite(matrix).all():
        # An invalid matrix cannot be ranked consistently by the fixed estimators.
        raise ValueError("Nonfinite healthy feature")
    # Return the complete matrix for fixed-pipeline scoring.
    return matrix


# Produce one ranking without receiving any candidate labels or evaluator rarity information.
def select(method, circuit, bits, models, tie):
    # Keep fixed phase costs distinct from incremental diversity decisions.
    phases, steps = {}, []
    # Random ranking pays for its own complete seed-zero shuffle.
    if method == "random":
        # Only seed zero has matching measured deployment costs.
        order, phases["ordering"] = measured(ranking.random_order, len(bits), 0)
        # Baselines do not supply numerical regression or classifier predictions.
        return order, None, phases, steps
    # Farthest-first Hamming selection pays only through the prefix used.
    if method == "diversity":
        # Include iterator creation in the initial charge.
        stream, phases["ordering"] = measured(diverse_indices, bits, tie)
        # Retain the raw incremental charges and every distinct candidate index.
        order = []
        # Each next call performs one real selector decision, including its lazy initialization.
        for _ in bits:
            # Stop timing before storing audit metadata.
            i, elapsed = measured(next, stream)
            # Convert NumPy or Python integer indices to portable JSON integers.
            order.append(index(i))
            # The kth cost applies only when at least k patterns are requested.
            steps.append(elapsed)
        # Keep the per-choice charges out of the fixed phase dictionary.
        return order, None, phases, steps
    # Restore only the already-fitted model, its feature mode and fixed tie priority.
    model, mode, frozen_tie = models[method]
    # A different tie rule could give a constant-score tree a different apparent result.
    if tie != frozen_tie:
        # Refuse an incoherent release before scoring.
        raise ValueError("Frozen tie priority differs")
    # Measure real topology and healthy simulation as two separate deployment phases.
    if mode == "full":
        # Build the topology summaries once for this method and pool.
        extractor, phases["topology"] = measured(FeatureExtractor, circuit)
        # Compute the complete numeric matrix for all scored candidates.
        matrix, phases["features"] = measured(healthy_matrix, extractor, bits)
    # The input-only method uses the actual frozen direct feature path.
    else:
        # No topology preparation or healthy simulator is needed here.
        matrix, phases["features"] = measured(feature_matrix, mode, circuit, bits)
    # Score all rows, including trained preprocessing, using only the frozen sklearn artifact.
    values, phases["scoring"] = measured(scores, model, method, matrix)
    # Sort raw, unrounded scores with the fixed priority for exact ties.
    order, phases["ordering"] = measured(ranked_order, values, tie)
    # Freeze full-precision scores for prediction and reproducibility checks.
    return order, values.tolist(), phases, steps


# Freeze all candidate IDs, scores and permutations before any evaluator labeling is allowed.
def freeze_all(folder, cfg, circuit, models, reserved):
    # Sequester the independent validation bits before generating final pools.
    occupied = set(reserved)
    # Keep deterministic fingerprints independent of raw replay timings.
    hashes = {}
    # Visit all five declared candidate seeds in fixed order.
    for seed in cfg["candidate_generator"]["seeds"]:
        # Generate this pool on the frozen uniform distribution.
        bits = candidates(circuit, cfg, seed)
        # Abort on any duplicate within or between populations.
        reserve(occupied, bits)
        # Store all 30 independent orderings of these same 1,000 candidates.
        orders = {str(s): ranking.random_order(len(bits), s) for s in cfg["permutation_seeds"]}
        # Bind each permutation to exact bit strings and row positions.
        frozen = {"candidates": ranking.identities(bits), "random_orders": orders, "orders": {}, "scores": {}}
        # Score each deployable selector on these healthy inputs only.
        for method in cfg["methods"]:
            # Use the same selection implementation as the later timed replays.
            order, values, _, _ = select(method, circuit, bits, models, cfg["tie_seed"])
            # Check learned orders against the original pre-unsealing deployment entry point.
            if method in models and order != frozen_order(BUNDLE, method, circuit, bits):
                # Refuse any mismatch introduced by separate timing of full-feature components.
                raise ValueError(f"Deployment entry point disagrees on {method}")
            # Preserve the complete permutation as produced before observing labels.
            frozen["orders"][method] = order
            # Keep all original candidate scores for held-out prediction diagnostics.
            if values is not None:
                # A second fit or calibration is never performed during evaluation.
                frozen["scores"][method] = values
        # Create a separate raw folder for the pool.
        path = folder / str(seed)
        # Avoid using or overwriting old pool evidence.
        path.mkdir()
        # Store the snapshot before any final rarity or candidate observations exist.
        ranking.save_json(path / "frozen.json", frozen)
        # Record a byte-level binding for all subsequent verification.
        hashes[str(seed)] = ranking.file_hash(path / "frozen.json")
    # Generate just the reference inputs now that the candidate identities are locked.
    ref = cfg["reference"]
    # Use the independent reference seed without materializing any outcome yet.
    bits = generate_patterns(len(circuit.inputs), ref["size"], ref["seed"])
    # Check reference-to-candidate overlap as well as reference uniqueness.
    reserve(occupied, bits)
    # Seal all five snapshots and all population identities before entering evaluator code.
    ranking.save_json(folder / "freeze.json", {"snapshots": hashes, "reference_ids_sha256": ranking.digest(ranking.identities(bits))})
    # Return only the separate reference bit strings for offline evaluator labeling.
    return bits


# Acquire complete evaluator-only detection masks with one bit per validated fault.
def observe(circuit, bits, positions):
    # Keep all per-vector detections independent of every other pattern.
    masks = []
    # Preserve candidate order so it can be matched exactly to the pre-label snapshot.
    for row in bits:
        # Use the complete fault detector without cross-pattern dropping.
        detected = detect_faults(circuit, row)
        # Encode the stable sorted fault IDs for compact independent reconstruction.
        masks.append(sum(1 << positions[f.id] for f in detected))
    # Each mask contains all distinct faults detected by that input.
    return masks


# Replay a real selector and all detector calls with wall and CPU phase accounting.
def replay(method, seed, cfg, circuit, models, frozen, expected, positions):
    # Regenerate the actual candidate pool separately inside each deployment timer.
    bits, generation = measured(candidates, circuit, cfg, seed)
    # Compare full input identities outside deployment timing.
    if ranking.identities(bits) != frozen["candidates"]:
        # Stop instead of timing a different pool or different input order.
        raise ValueError("Replay inputs changed")
    # Recompute the entire real order on the freshly generated candidate bits.
    order, values, phases, steps = select(method, circuit, bits, models, cfg["tie_seed"])
    # Include generation exactly once as a fixed cost for every nonempty prefix.
    phases["generation"] = generation
    # Ensure that both raw scores and each complete ordering match the blind snapshot.
    if order != frozen["orders"][method] or values != frozen["scores"].get(method):
        # Never attach a timer to a different candidate sequence.
        raise ValueError(f"Replay ranking changed for {method}")
    # Save every detector call independently of selector overhead.
    simulation = []
    # Visit the exact candidate sequence actually selected by this method.
    for i in order:
        # Time only the real fault simulation and creation of its detection set.
        detected, elapsed = measured(detect_faults, circuit, bits[i])
        # Compare the complete detected set against the evaluator's observation outside both clocks.
        if sum(1 << positions[f.id] for f in detected) != expected[i]:
            # Fail on even a single differing stem or branch identity.
            raise ValueError(f"Wrong replay detection set on {method}, candidate {i}")
        # Keep raw durations for exact prefix and first-crossing accounting.
        simulation.append(elapsed)
    # Report components only once; the evaluator reconstructs all prefix costs from these.
    return {"fixed": phases, "selection": steps, "simulation": simulation}


# Run the complete ordered collection; do not expose evaluation labels to a selector.
def main():
    # Reproduction can use an unused output directory without replacing the original run.
    parser = argparse.ArgumentParser(description=__doc__)
    # Bulk data stays outside version control and must be kept for independent auditing.
    parser.add_argument("--output", type=Path, default=BULK)
    # Fail before producing partial files if an earlier run already uses this destination.
    folder = parser.parse_args().output
    # Verify the immutable training bundle and independent validation record.
    cfg, models, circuit, ids, reserved = inputs()
    # Create one fresh output directory so an older run can never be silently mixed in.
    folder.mkdir(parents=True, exist_ok=False)
    # Freeze all orders first, before asking the detector for any reference or candidate labels.
    ref_bits = freeze_all(folder, cfg, circuit, models, reserved)
    # The separate file is durable evidence of the five pre-label snapshots.
    seal = ranking.read_json(folder / "freeze.json")
    # Report the milestone before moving to evaluator-only observations.
    print("Froze all five pools before reference or candidate labeling.", flush=True)
    # Define stable bit positions using the independently checked universe.
    positions = {fault: i for i, fault in enumerate(ids)}
    # Measure offline reference acquisition independently of all online replay timers.
    masks, ref_time = measured(observe, circuit, ref_bits, positions)
    # Persist the complete independent sample and exact fault dictionary for auditing.
    ranking.save_json(folder / "reference.json", {"ids": ids, "candidates": ranking.identities(ref_bits),
                                                # Use hex for portable arbitrary-width masks.
                                                "masks": [format(m, "x") for m in masks], "seconds": ref_time})
    # Bind raw timings and evaluator-only label acquisitions to the compact published result.
    evidence = {"freeze.json": ranking.file_hash(folder / "freeze.json"), "reference.json": ranking.file_hash(folder / "reference.json")}
    # Replays are performed only on the input pools from the sealed snapshots.
    for pool_index, seed in enumerate(cfg["candidate_generator"]["seeds"]):
        # Read and verify this pool's original blind freeze before accessing any labels.
        path = folder / str(seed)
        # Recheck immutable snapshot bytes after reference acquisition.
        if ranking.file_hash(path / "frozen.json") != seal["snapshots"][str(seed)]:
            # Reject any possible replacement of the original prediction records.
            raise ValueError("Pre-label snapshot changed")
        # Load all candidate identities and method-specific blind orders.
        frozen = ranking.read_json(path / "frozen.json")
        # Independently regenerate candidates before obtaining evaluator observations.
        bits = candidates(circuit, cfg, seed)
        # Check identity at the label join, without using model output.
        if frozen["candidates"] != ranking.identities(bits):
            # Prevent a silent row shift between predictions and detections.
            raise ValueError("Candidate identity mismatch before labeling")
        # Account for offline candidate-matrix acquisition separately from deployment.
        truth, labeling = measured(observe, circuit, bits, positions)
        # Keep the complete labels with identity and timing in the original input order.
        ranking.save_json(path / "labels.json", {"candidates": frozen["candidates"], "seconds": labeling,
                                                # Store all uncollapsed fault identities with no row filtering.
                                                "masks": [format(m, "x") for m in truth]})
        # Rotate starting positions across pools and repetitions to balance temporal drift.
        runs = []
        # Each method receives exactly three full replays on this pool.
        for rep in range(cfg["timing"]["replays"]):
            # Rotate a complete method permutation without interleaving phases across methods.
            start = (pool_index + rep) % len(cfg["methods"])
            # Preserve execution order alongside the raw durations.
            run = {}
            # Recompute actual candidate, selector and detector operations for every method.
            for method in cfg["methods"][start:] + cfg["methods"][:start]:
                # Store only verified measurements matched to this seed and frozen ranking.
                run[method] = replay(method, seed, cfg, circuit, models, frozen, truth, positions)
            # Save every repetition rather than selecting a favorable run.
            runs.append(run)
        # Persist raw two-clock measurements and all component durations.
        ranking.save_json(path / "timing.json", runs)
        # Include every source of measured outcomes in the evidence manifest.
        for file in ("frozen.json", "labels.json", "timing.json"):
            # Store a relative path so a fresh checkout can reproduce the evidence.
            evidence[f"{seed}/{file}"] = ranking.file_hash(path / file)
        # Report completion only after all 15,000 full detector calls passed equality checks.
        print(f"Verified all 15 replays for pool {seed}.", flush=True)
    # Record provenance, measured machine configuration and the fully verified data locations.
    origin = {"protocol": ranking.file_hash(ROOT / "configs/c1908_final_v1.json"), "manifest": MANIFEST_HASH,
              # Tie all raw observations to the independent validation and exact acquisition code.
              "validation": ranking.file_hash(validation.REPORT), "collector": ranking.file_hash(Path(__file__)),
              # Include runtime environment so absolute timings can be interpreted.
              "python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "sklearn": sklearn.__version__}
    # Publish a completion record only when every replay and detection comparison passed.
    ranking.save_json(folder / "acquisition.json", {"source": origin, "sha256": evidence})


# Run the scientifically fixed experiment in the locked numerical environment.
if __name__ == "__main__":
    # Limit numeric operations to the same single-thread configuration as development.
    with threadpool_limits(limits=1):
        # Launch the complete acquisition under the published model and protocol hashes.
        main()
