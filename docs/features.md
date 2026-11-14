# Feature schema v1

The extractor creates **35 numeric columns** from a circuit and one input vector:
19 columns describe circuit structure and 16 summarize the current healthy logic
values. `FEATURE_NAMES` in `src/dft_effectiveness/features.py` defines their order;
`FEATURE_SCHEMA_VERSION` is `dft_features_v1`.

The same columns work for circuits of different sizes. Features never use fault
lists, detection counts, simulation runtimes, other candidates, or fitted dataset
statistics. Each extraction performs one fault-free simulation. Preparing an
extractor computes topology once and can be reused across any candidate order.

## Definitions

A **signal** is a primary input or gate output. Every signal is included, including
unused inputs and gates disconnected from observed outputs. A gate output that is
also a primary output participates in both groups.

A signal's **fanout** counts receiving gate pins plus primary-output ports. Repeated
pins count separately: if `a` drives both pins of `XOR(a,a)` and is also a primary
output, its fanout is three. Unused signals have fanout zero. This receiver-count
convention agrees with the circuit connectivity used in the fault model, but
extracting features does not enumerate faults.

Primary inputs have **depth zero**. Each gate output has depth one plus the greatest
depth of its input signals. Let $D$ be the maximum depth across the whole circuit.
Gate outputs are assigned to fixed groups by normalized depth $d/D$:

- `early`: $(0, 1/3]$;
- `middle`: $(1/3, 2/3]$;
- `late`: $(2/3, 1]$.

These are fixed intervals, not sample-fitted quantiles. A circuit with no gates
has $D=0$ and all three groups are empty. Boundary assignment uses integer
arithmetic to avoid floating-point rounding differences.

For a group $G$, its **one-fraction** is the number of signals whose healthy value
is one divided by the number of signals in $G$. Empty groups return zero, not NaN.
Structural group fractions distinguish an absent gate/depth group from a present
group with all outputs zero.

| Columns | Count | Definition |
| --- | ---: | --- |
| `input_count`, `output_count`, `gate_count`, `signal_count` | 4 | Number of declared inputs, observed output ports, gates, and unique signals |
| `max_depth` | 1 | Maximum gate depth $D$ |
| `mean_gate_fanin` | 1 | Total gate-input pins / number of gates; zero if no gates |
| `mean_signal_fanout` | 1 | Total receiver count / number of signals, including unused signals |
| `fanout_signal_fraction` | 1 | Signals with fanout greater than one / number of signals |
| `gate_fraction_<type>` | 8 | Gates of this type / number of gates |
| `depth_fraction_<group>` | 3 | Gates in this depth group / number of gates |
| `input_one_fraction` | 1 | One-fraction across primary inputs |
| `gate_output_one_fraction` | 1 | One-fraction across all gate outputs |
| `output_one_fraction` | 1 | One-fraction across primary-output ports |
| `fanout_weighted_one_fraction` | 1 | $\sum_s f_s v_s / \sum_s f_s$, where $f_s$ is receiver count and $v_s$ is healthy value |
| `depth_weighted_one_fraction` | 1 | $\sum_s d_s v_s / \sum_s d_s$, where $d_s$ is signal depth; zero when all depths are zero |
| `gate_one_fraction_<type>` | 8 | One-fraction across outputs of this gate type |
| `depth_one_fraction_<group>` | 3 | One-fraction across gate outputs in this depth group |

Gate-type suffixes appear in this order: `and`, `nand`, `or`, `nor`, `xor`, `xnor`,
`not`, `buf`. The parser maps BENCH's `BUFF` alias to `BUF`. Depth-group suffixes
appear in the order `early`, `middle`, `late`. Every numeric value is a finite
Python float. Weighted means use zero if their total weight is zero.

For a hand check, take $n=a\cdot b$ and $y=\overline{n}$ with $(a,b)=(1,0)$.
The dot is Boolean AND and the bar is inversion. Values are $(a,b,n,y)=(1,0,0,1)$.
All four signals have fanout one, giving a fanout-weighted one-fraction of $2/4$.
Only $n$ and $y$ have positive depths, one and two, so the depth-weighted
one-fraction is $(1\times0+2\times1)/(1+2)=2/3$. The multiplication in this
weighted average is ordinary arithmetic on numeric weights and bits.

## Generate and inspect features

From the repository root:

```bash
.venv/bin/python scripts/extract_features.py
```

Defaults reproduce all **1,000 c432 candidates**, in order, from seed **20261109**
using `random.Random(seed).randrange(2)` in primary-input declaration order.
Generation does not read the pilot label files or run either fault simulator.
Duplicates are retained if they occur. Other development workloads can set
`--bench`, `--count`, `--seed`, `--output-dir`, and `--summary` explicitly.

- `data/processed/c432_features.csv`: 1,000 rows, with `pattern_id` and `inputs`
  metadata followed by the 35 numeric columns. This regenerable bulk file is ignored.
- `data/processed/c432_features_metadata.json`: schema, provenance, diagnostics,
  and runtime summary next to the CSV; also ignored.
- `results/c432_feature_summary.json`: the same compact report, versioned in Git.
- `notebooks/03_feature_extraction.ipynb`: executed explanations, hand calculations,
  candidate alignment check when pilot data are available, and feature distributions.
  The notebook also saves `results/c432_feature_distributions.png`.

The report records original netlist and implementation SHA-256 hashes, the exact
CSV hash, Python version, input/output declaration order, and an ordered candidate
hash. The candidate hash is SHA-256 of the UTF-8 bytes from
`json.dumps(records, sort_keys=True)`, with each record containing only integer
`pattern_id` and string `inputs`. Per-column ranges, means, unique-value counts,
and constant-column names are descriptive diagnostics; they do not change features.

Construct model inputs using the explicit whitelist, preserving leading zeros
when reading candidate bits:

```python
import pandas as pd
from dft_effectiveness.features import FEATURE_NAMES

# Read raw input vectors as strings so leading zeros survive CSV loading.
table = pd.read_csv("data/processed/c432_features.csv", dtype={"inputs": "string"})
# Select exactly the versioned numeric columns, keeping metadata out of model inputs.
X = table.loc[:, list(FEATURE_NAMES)]
```

Future label joins must verify circuit/source identity, generation settings,
candidate IDs **and actual bit strings**, not just matching row counts. The
notebook compares ordered `(pattern_id, inputs)` pairs with the existing pilot,
when available, after feature generation; it does not incorporate fault labels
into features. Candidate IDs restart at zero for each dataset and are not globally
unique across circuits or seeds.

## Interpretation and limits

Structural columns are constant within a circuit and cannot distinguish its
patterns. They provide context for later experiments across circuits. In this
c432 pool, 22 columns are constant and 13 vary: all 19 structural columns are
constant, and c432 has no OR, XNOR, or BUF gates. All columns are retained so the
schema stays consistent. Features summarize logic values, not switching activity
between successive patterns, and do not uniquely identify every input vector.

No scaler, feature selector, model, training split, empirical rare-fault definition,
or ranking is fitted by this milestone. Later learned transformations must be fit
on training data only. Keep c499/c1355 grouped and reserve c1908 for final evaluation.
Feature variation alone does not establish predictive value or coverage improvement.

The report times one-time topology preparation separately from calls to
`FeatureExtractor.extract`, which include healthy simulation. Extraction timings
exclude netlist parsing, candidate generation, diagnostics, and file I/O, and vary
by machine and load. Future end-to-end comparisons must include the relevant
preparation, feature, prediction, ranking, and selected-pattern simulation costs.
