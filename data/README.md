# Data

## Initial ISCAS-85 benchmarks

Downloaded on **2026-11-07** (America/New_York) from the
[USC SPORT Lab circuit benchmark collection](https://sportlab.usc.edu/~msabrishami/benchmarks.html).
These are circuit descriptions, not labeled pattern-effectiveness datasets.
Pattern generation, features, and fault-simulation labels will be produced separately.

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
[comparison](../results/c17_validation.json). c432 currently has structural
validation only. No fault-simulation labels have been generated.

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

The other proposed circuits (c499, c880, c1355, and c1908) are available from the
same collection and will be added when the initial simulator is validated.
c1908 remains reserved for final evaluation.

## Generated data

Store generated pattern features and fault-detection labels in `processed/`.
Those generated files are ignored by Git. Reproducible generation scripts and
their configuration belong in the repository.

No generated datasets have been added yet.
