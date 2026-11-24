# Can a model prioritize patterns that detect rare faults?

On c432 the classifier found 27 of 33 rare faults in 50 patterns. The best of 30 random shuffles found 21, and input diversity found one. The same method found five of 97 rare faults on c880 and zero on c499 and c1355 at that budget. The c432 result shows that a classifier trained on other circuits can prioritize rare faults on an individual circuit. These three held-out families provide no consistent advantage over random ordering or input diversity.

## Distinct faults found

The primary measure averages the fraction of distinct rare faults found after each prefix from one through 250 patterns. This rewards early discovery and gives no extra credit for finding the same fault again. Each row uses one 1,000-pattern held-out pool. The 30 shuffles measure variation in the order of those same patterns.

| Circuit | Rare faults | Random mean at 50 [range] | Diversity at 50 | Model at 50 | Random mean coverage through 250 | Diversity | Model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | 33 | 6.3 [0–21] | 1 | 27 | 40.3% | 58.5% | **88.0%** |
| c880 | 97 | 9.4 [0–43] | 19 | 5 | 20.7% | **39.0%** | 30.8% |
| c499 | 72 | 11.6 [6–21] | 3 | 0 | 34.0% | **36.1%** | 2.0% |
| c1355 | 375 | 42.4 [16–69] | 40 | 0 | **26.0%** | 25.5% | 0.0% |

On this first-quarter measure the model exceeded 30 of 30 shuffles on c432, 27 on c880, and zero on each member of the held-out c499/c1355 family. The model's first rare hit came at pattern 202 on c499 and 568 on c1355. The full pools reached 33/33, 83/97, 72/72, and 327/375 rare faults in table order. Every permutation of a pool has the same ceiling.

The classifier also reduced **total distinct coverage at 50** relative to both baselines on all four circuits. The total universe includes common, rare and reference-unobserved faults.

| Circuit | Total modeled faults | Random mean at 50 | Diversity at 50 | Model at 50 |
| --- | ---: | ---: | ---: | ---: |
| c432 | 864 | 742.9 | 757 | 576 |
| c880 | 1,760 | 1,498.3 | 1,534 | 1,445 |
| c499 | 998 | 775.5 | 704 | 466 |
| c1355 | 2,710 | 2,174.7 | 2,237 | 674 |

## Runtime at a fixed budget and a fixed coverage target

Online time includes the ordering work needed to produce the prefix and the actual detector calls for the selected patterns. Only random seed 0 was timed. At 50 patterns its distinct rare-fault counts were 1, 31, 9 and 42 in table order. Times are medians of three rotating, single-threaded replays per method and circuit on an arm64 Mac. Every replay recomputed its ordering and checked every full detection set.

| Circuit | Seconds for 50 patterns, random / diversity / model | Patterns to half the rare faults, random / diversity / model | Seconds to half the rare faults, random / diversity / model |
| --- | --- | --- | --- |
| c432 | 0.051 / 0.055 / 0.180 | 501 / 82 / **2** | 0.521 / **0.088** / 0.129 |
| c880 | 0.153 / 0.155 / 0.402 | 330 / **165** / 201 | 0.836 / **0.439** / 0.773 |
| c499 | 0.070 / 0.071 / 0.223 | **142** / 183 / 537 | **0.226** / 0.287 / 0.941 |
| c1355 | 0.231 / 0.207 / 0.576 | **295** / 317 / 676 | **1.253** / 1.341 / 3.221 |

On c432 the model found half the rare faults in two simulations, but preparing and scoring the whole pool took enough time for diversity to reach that target sooner. At complete rare coverage on c432 the model was fastest of the timed orders at 332 patterns and 0.473 s, followed by diversity at 517 and 0.547 s, then seed 0 at 739 and 0.770 s. On c880 and c1355 the entire pool fell short of 90% rare coverage. The results include 50%, 90% and 100% first crossings and all three raw timings at each attainable target. [Machine-readable results](../results/rare_fault_summary.json)

Random pays for a shuffle. Diversity selects the pattern with the largest minimum Hamming distance to those already selected, and pays only for selections through the requested prefix. The model pays for topology preparation, healthy feature extraction on all 1,000 candidates, probability scoring and sorting before its first simulation. Online times exclude offline labeling and training, file I/O and result checks. Simulating and tallying the 16,384 reference vectors took 37.99 s. Preparing the four training pools took 10.49 s in total, and the three classifier fits took 0.062 s altogether.

## Positive-pattern retrieval

A positive pattern detects at least one reference-defined rare fault. Average precision (AP) measures how well the model ranks these patterns, and prevalence is the share of positives in the full pool. Precision at 50 is the positive share of the selected 50. Recall is the share of all positives retrieved by then.

| Circuit | Positives / 1,000 | Prevalence | Model AP | Model positives at 50 | Precision at 50 | Recall at 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | 40 | 4.0% | 0.447 | 20 | 40% | 50.0% |
| c880 | 48 | 4.8% | 0.073 | 6 | 12% | 12.5% |
| c499 | 86 | 8.6% | 0.056 | 0 | 0% | 0% |
| c1355 | 129 | 12.9% | 0.082 | 0 | 0% | 0% |

On c880 the first 50 model-ranked patterns contained six positives, compared with four for diversity. Those six positives collectively covered five distinct rare faults, while diversity's four positives covered 19. This illustrates the difference between finding positive patterns and covering many different faults.

For the proposal's lower-total-count analysis, the evaluator included all patterns at or below their circuit's median detection count, including ties. On c880 this stratum contained 22 positives. At 50 patterns the model retrieved five, diversity three, and random a mean of 1.13. On c432 there was one such positive. Neither the model nor diversity retrieved it by 50, and the random mean was 0.07. On c499 and c1355 the stratum contained zero positives, so its recall is undefined. Counts, precision and recall for all methods and eight budgets are in the results file.

## Independent reference pools and threshold sensitivity

Each development circuit received 4,096 uniformly generated binary vectors with an independent fixed seed. Complete input strings were checked for overlap with training, evaluation, independent simulator-validation patterns, the historical c432 holdout and replication pools, and the other new references. Each vector was simulated against the complete uncollapsed stuck-at fault universe. A fault qualified as rare if the reference detected it 1–20 times, inclusive. The measured frequencies describe difficulty under the uniform input distribution.

| Circuit | 0 observations | 1–10 | 11–20 | 21–40 | 41 or more |
| --- | ---: | ---: | ---: | ---: | ---: |
| c432 | 10 | 18 | 15 | 39 | 782 |
| c880 | 12 | 76 | 21 | 72 | 1,579 |
| c499 | 8 | 9 | 63 | 29 | 889 |
| c1355 | 8 | 243 | 132 | 14 | 2,313 |

Sampling uncertainty matters at the cutoff. For one observation in 4,096 the marginal 95% Wilson interval is 0.0043%–0.1382%. For 20 observations it is 0.3163%–0.7530%. Zero observations yield an upper bound of 0.0937%. Those faults stayed in a separate reference-unobserved group. The c880 held-out pool discovered nine of its 12 unobserved faults. Random seed 0 found all nine by pattern 50, the random mean was 1.2, and diversity and the model had found zero. No other circuit's held-out pool discovered a reference-unobserved fault. [All frequency histograms and rare fault IDs](../results/rare_reference_summary.json)

Sensitivity analysis changes only the evaluator's rare set. The same fitted scores and frozen orders were used at every cutoff. Cells show mean distinct rare coverage over prefixes 1–250, in percent, in the order **random mean / diversity / model**.

| Circuit | 0.25% (1–10 observations) | 0.5% (1–20) | 1% (1–40) |
| --- | --- | --- | --- |
| c432 | 38.8 / 64.6 / 99.6 | 40.3 / 58.5 / 88.0 | 53.5 / 64.5 / 89.8 |
| c880 | 18.5 / 38.9 / 27.9 | 20.7 / 39.0 / 30.8 | 35.3 / 43.3 / 44.1 |
| c499 | 32.9 / 39.1 / 3.3 | 34.0 / 36.1 / 2.0 | 35.3 / 35.2 / 2.0 |
| c1355 | 21.3 / 19.4 / 0.0 | 26.0 / 25.5 / 0.0 | 27.0 / 26.0 / 0.0 |

## Training and reproduction

Each fold held out one complete family. c499 and c1355 shared one fit trained only on c432 and c880. The other two folds trained on the remaining whole families. Each training circuit supplied 1,000 patterns labeled with its own frozen reference map. All three folds met the fixed support rule. The classifier used balanced logistic regression with fixed regularization (C = 1), a training-only constant-column filter and standardization, and the 35 healthy circuit/pattern features. It ranked by descending positive-class score, breaking ties with the existing seeded priority. These class-weighted scores are used for ordering. c1908 remains sealed.

The four outer pools were previously examined in the total-coverage experiments and reused here for paired comparison. All rankings for the four pools were frozen before this run generated any evaluation labels. The classifier received only circuit topology and input patterns at scoring time. The held-circuit rare maps were available to the evaluator alone for that fold. In particular, c499 and c1355 represent two circuits in one held-out family. This is development evidence from three families and one candidate pool per circuit. [Protocol and seeds](../configs/rare_fault_v1.json) · [Original cross-circuit design](cross-circuit.md)

From the repository root, run the following commands in sequence.

```bash
.venv/bin/python scripts/build_rare_reference.py
.venv/bin/python scripts/run_rare_faults.py
.venv/bin/python -m pytest -q
```

The two summaries record source and evidence fingerprints. The ignored directory `data/processed/rare_fault_v1/<circuit>/` holds the exact input vectors, per-vector reference detection masks, per-fault frequencies and Wilson intervals, frozen permutations and scores, evaluation labels and raw replay components. Wall-clock times and hashes that include timing fields vary across runs.
