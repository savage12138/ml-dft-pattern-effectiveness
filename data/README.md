# Data

## Initial ISCAS-85 benchmarks

Downloaded on **2026-11-07** (America/New_York) from the
[USC SPORT Lab circuit benchmark collection](https://sportlab.usc.edu/~msabrishami/benchmarks.html).
These are circuit descriptions, not labeled pattern-effectiveness datasets.
The pilot generates candidate patterns and fault-simulation labels separately.
The feature pipeline uses only the circuit and current candidate input bits.

| Circuit | Role | Inputs | Outputs | Gate definitions | Original file / download |
| --- | --- | ---: | ---: | ---: | --- |
| c17 | Simulator validation | 5 | 2 | 6 | [c17.bench](https://sportlab.usc.edu/~msabrishami/files/bench/c17.bench) |
| c432 | First development experiment | 36 | 7 | 160 | [c432.bench](https://sportlab.usc.edu/~msabrishami/files/bench/c432.bench) |

Files are stored in `raw/` with their original names and bytes. No transformations
were applied. Their SHA-256 digests are recorded in [`raw/SHA256SUMS`](raw/SHA256SUMS).
The repository's `.gitattributes` preserves the original CRLF line endings across
Git checkouts so automatic line-ending conversion cannot change these digests.

The counts above were checked against the gate definitions, rather than inferred
from filenames or header comments. c432 contains 40 NOT, 79 NAND, 19 NOR, 4 AND,
and 18 XOR definitions; its original header comments contain inconsistent counts
and have been preserved unchanged.

Initial checks passed for supported syntax, unique drivers, defined signal
references, output references, gate arity, and acyclic connectivity. These checks
do not establish functional correctness or validate fault-detection labels.

The project now also includes a fault-free simulator. Its c17 outputs match
independently simplified Boolean equations for all 32 input patterns; see the
[walkthrough](../notebooks/01_circuit_simulation.ipynb) and
[comparison](../results/c17_validation.json). Single stuck-at simulation is also
implemented under the [explicit fault model](../docs/fault-model.md). Independent
Icarus Verilog comparisons cover all c17 patterns and 66 c432 reference patterns,
including every fault in their respective universes. c432 validation is sampled.

## Re-download and verify

Run from the repository root. These commands replace the two raw files with the
versions currently served by the source; the checksum check detects any change
from the versions used to start this project.

```bash
curl --fail --location --silent --show-error --proto '=https' --proto-redir '=https' \
  --output data/raw/c17.bench \
  'https://sportlab.usc.edu/~msabrishami/files/bench/c17.bench'
curl --fail --location --silent --show-error --proto '=https' --proto-redir '=https' \
  --output data/raw/c432.bench \
  'https://sportlab.usc.edu/~msabrishami/files/bench/c432.bench'
shasum -a 256 -c data/raw/SHA256SUMS
```

If a checksum differs, inspect the source change before accepting a new version.
The committed copies remain the reference versions for this project.

## Cross-circuit development benchmarks

These three original USC SPORT Lab files were downloaded on 2026-11-23. Their
raw bytes are pinned in a [separate checksum manifest](raw/SHA256SUMS.cross-circuit)
to preserve the fingerprint of the original c432 experiment. Verify them from
the repository root with `shasum -a 256 -c data/raw/SHA256SUMS.cross-circuit`.

| Circuit | Inputs | Outputs | Gate definitions | Uncollapsed faults | Original BENCH file |
| --- | ---: | ---: | ---: | ---: | --- |
| c499 | 41 | 32 | 202 | 998 | [USC c499](https://sportlab.usc.edu/~msabrishami/files/bench/c499.bench) |
| c880 | 60 | 26 | 383 | 1,760 | [USC c880](https://sportlab.usc.edu/~msabrishami/files/bench/c880.bench) |
| c1355 | 41 | 32 | 546 | 2,710 | [USC c1355](https://sportlab.usc.edu/~msabrishami/files/bench/c1355.bench) |

Each netlist passed structural parsing and independent native-Verilog checks of
healthy and every single-fault output on 18 reference inputs. Complete reports
are in `results/<circuit>_fault_validation.json`. The linked
[cross-circuit experiment](../docs/cross-circuit.md) keeps c499 and c1355 in the
same family for both levels of validation. c1908 was excluded throughout development.

The ignored directory `processed/cross_circuit_v1/<circuit>/` holds the ordered
training labels, pre-label outer ranking snapshot, and fresh evaluation labels
and raw replay costs. Circuit name, pool, candidate ID and bit string identify
a row. A fault ID belongs to the universe of its own circuit.

## Generated data

Store generated pattern features and fault-detection labels in `processed/`.
Those generated files are ignored by Git. Reproducible generation scripts and
their configuration belong in the repository.

The first pilot is reproducible with `.venv/bin/python scripts/run_pilot.py` after
successful current-source validation with `scripts/validate_faults.py`.

The default label generator uses deductive fault-list propagation. The fault
universe, candidate seed, schema, and full per-pattern labels retain the same
meaning as the original serial pilot; only the algorithm and measured timings
change. The serial detector remains available for exact set comparisons.

- `processed/c432_pilot.jsonl`: 1,000 unfiltered candidates, seed 20261109. Each row
  has `pattern_id`, input bits in original declaration order, the complete sorted
  `detected_faults` list, `detection_count`, and `simulation_seconds`.
- `processed/c432_pilot_metadata.json`: generation settings, all 864 fault IDs,
  source fingerprints, coverage diagnostics, and runtime measurements.
- The [versioned pilot summary](../results/c432_pilot_summary.json) stores a
  deterministic hash of inputs/labels excluding variable timing measurements.
- The external-check sample uses seed 99173 and is separate from the candidate
  pool and the 4,096-vector rarity reference pool.

Do not filter duplicate or ineffective patterns or remove already-detected faults
from later labels. Undetected faults are retained in the coverage denominator.
The pilot contains full detection sets and counts. The ranking experiment below
adds held-out model scores. The rare-fault experiment uses separate reference detections.

Generate features separately with `.venv/bin/python scripts/extract_features.py`:

- `processed/c432_features.csv`: the same 1,000 candidates in the same order,
  with `pattern_id` and `inputs` metadata plus 35 numeric feature columns.
  Read `inputs` as text to preserve leading zeros. Use the explicit `FEATURE_NAMES`
  whitelist to form model inputs, excluding IDs, raw vectors, and any future labels.
- `processed/c432_features_metadata.json`: schema, hashes of source code, netlist,
  candidates, and CSV, plus descriptive column statistics and extraction timing.
- The identical [compact report](../results/c432_feature_summary.json) is versioned.
  See the [feature definitions](../docs/features.md) and
  [walkthrough](../notebooks/03_feature_extraction.ipynb) for interpretation.

Feature generation regenerates input vectors from the pilot seed and input order;
it does not read label files or simulate faults. Verify both candidate IDs and bit
strings, along with source and generation settings, before any later label join.
No scaling, feature selection, splitting, or model fitting occurs in extraction.

## c432 ranking records

Run `.venv/bin/python scripts/run_ranking_experiment.py` to regenerate the ignored
directory `processed/c432_ranking_v1/`. IDs start at zero within each pool. Pair
records by pool, candidate ID and full input bit string.

| File | Contents |
| --- | --- |
| `development.jsonl` | All 1,000 ordered pilot rows with full detected-fault sets and counts. The timing-free fingerprint matches the original pilot. |
| `test.jsonl` | All 1,000 independently drawn test rows in generation order, with the same label schema. |
| `frozen.json` | Test IDs and bits, every learned score in input order, the four learned permutations and all 30 random permutations, written before test labeling. |
| `evaluation.json` | Development split indices, full coverage curves and three rotating timing replays, including individual detector durations and cumulative online time. |

The versioned summary records SHA-256 hashes for these four files. Label and
candidate fingerprints exclude timings. Per-replay elapsed values and their file
hashes are run-specific. [Methods and results](../docs/ranking-experiment.md) ·
[Compact results](../results/c432_ranking_summary.json)

## Empirical rare-fault records

Run `.venv/bin/python scripts/build_rare_reference.py` and then
`.venv/bin/python scripts/run_rare_faults.py` from the repository root. Each
development circuit has an ignored directory `processed/rare_fault_v1/<circuit>/`.

| File | Contents |
| --- | --- |
| `reference.json` | The 4,096 reference IDs and input strings, a sorted fault dictionary, and one hexadecimal detection mask per input. Bit zero represents the first fault. |
| `frequencies.csv` | A row per fault with its detection count, estimated uniform-input probability and marginal 95% Wilson interval. |
| `frozen.json` | Evaluation candidate IDs, input strings, classifier scores, three method orders and all 30 random permutations. |
| `evaluation.json` | Complete held-out labels and all three verified timing replays for each method. |

The [reference summary](../results/rare_reference_summary.json) records the
per-circuit histograms, rare sets, reference-unobserved IDs and fingerprints.
The [experiment report](../docs/rare-faults.md) gives the principal comparisons
and links to the complete machine-readable results.

## Final c1908 benchmark and observations

The [original USC SPORT Lab c1908 BENCH file](https://sportlab.usc.edu/~msabrishami/files/bench/c1908.bench) was acquired on 2026-11-23 after the model and protocol freeze. Original bytes are stored in `raw/c1908.bench`. Run `shasum -a 256 -c data/raw/SHA256SUMS.c1908` from the repository root to verify the acquisition. The two independent parsers agreed on the 33 primary inputs, 25 outputs and fault universe. The production parser found 880 gates and 3,816 uncollapsed faults. Both Python engines agreed with the native-Verilog reference on each healthy and single-fault output vector for all 18 reserved validation patterns. [Validation report](../results/c1908_fault_validation.json)

The original raw evidence is under the ignored `processed/c1908_final_v1/` directory. `freeze.json` fingerprints all five pre-label ranking snapshots and reference input identities. `reference.json` contains the evaluator's 4,096 inputs, hexadecimal detection masks and the sorted fault-ID dictionary. For each pool seed, `frozen.json` contains the exact inputs, raw scores and full permutations. `labels.json` contains the same input identities and all 1,000 complete fault masks. Bit zero denotes the first fault ID. `timing.json` retains the three rotations, fixed phases, incremental diversity costs and an individual pair of wall/CPU seconds for every detector call. The small result summary binds all raw files by SHA-256. [Final experiment and reproduction](../docs/c1908-final.md)
