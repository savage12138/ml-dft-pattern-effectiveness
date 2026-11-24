# Ranking 1,000 held-out c432 test patterns

At a budget of 50 patterns, random ordering averaged **747.87 distinct faults**. The best learned ordering at that budget was SPE with **732**. At a target of 98% of all 864 faults, the ordering mattered in the other direction. SPE found 847 faults in **186 patterns** and **0.320 s** median component-accounted online time. The timed random permutation reached the target in **724 patterns** and **0.755 s**. These are observations on one independently generated c432 pool.

## Development and evaluation

The development pool reproduces the pilot's 1,000 ordered inputs, complete fault sets and counts (seed 20261109). Its numerical feature matrix also reproduces the original feature CSV byte-for-byte when serialized with the original IDs and input strings. The driver checks the c17, sampled c432 and all-gates independent validation reports against their netlists and current simulator sources before labeling. Every candidate retains its full label, including faults detected by earlier candidates.

A bit-vector group split (seed 20261123) produced 750 training and 250 validation rows. Training determined the constant-feature mask, scaling, PCA bases and regressor parameters for each trial. Model inputs were restricted to the 35-column whitelist. Thirteen columns varied across development. The supervised target was a candidate's complete detection count. Selection maximized mean distinct coverage as a fraction of 864 at validation budgets 10, 25, 50 and 100. Ties favored lower validation count RMSE, then the earlier declared grid entry.

| Method | Trials | Selected or fixed setting | Validation mean coverage | Test MAE | Test RMSE | Test R² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Ridge | 4 | α = 0.1 | 73.50% | 9.70 | 12.17 | 0.780 |
| Random forest | 8 | 50 trees, depth 8, minimum leaf 2 | 73.06% | 7.36 | 9.70 | 0.861 |
| PCA + ridge | 12 | 90% retained variance, α = 0.1 | 73.23% | 12.05 | 14.79 | 0.676 |
| SPE | Fixed | 95% retained variance | — | — | — | — |

The forest used the original varying feature axes and one worker. PCA + ridge retained five components in its final fit. SPE retained seven and scored the squared reconstruction residual in standardized feature space. It used only healthy feature vectors and ranked larger residuals first.

The driver fitted fresh models on all development rows before generating test seed 20261124. All 1,000 test vectors were unique and disjoint from all 1,000 development vectors. Before simulating any test pattern, it wrote all method scores, candidate identities and full permutations to disk. Every model shared the same exact-tie priority within each partition (validation seed 2026112301, test seed 2026112401). Full refits, budget choices and settings were fixed before evaluation. [Fixed protocol](../configs/c432_ranking_v1.json)

## Held-out distinct coverage

Each entry counts fault IDs in the union of the first *k* full detection sets. Divide by 864 for coverage as a fraction. The random mean and observed range use seeds 0 through 29 on the same pool. Seed 0 is shown separately because it is the timed baseline.

| Patterns | Random mean [min–max] | Random seed 0 | Ridge | Random forest | PCA + ridge | SPE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 89.23 [38–171] | 60 | 169 | 177 | 169 | 72 |
| 10 | 419.83 [325–502] | 444 | 371 | 462 | 365 | 388 |
| 25 | 629.03 [525–686] | 661 | 459 | 544 | 561 | 636 |
| 50 | 747.87 [680–798] | 755 | 600 | 625 | 660 | 732 |
| 100 | 796.87 [772–823] | 801 | 749 | 717 | 753 | 806 |
| 250 | 827.97 [811–844] | 822 | 849 | 842 | 851 | 848 |
| 500 | 842.43 [830–852] | 832 | 851 | 850 | 851 | 852 |
| 1000 | 852.00 [852–852] | 852 | 852 | 852 | 852 | 852 |

The forest predicted individual counts most accurately. Its top 50 candidates nevertheless covered 625 distinct faults, below every one of the 30 random orderings at that budget. At 250 patterns, all four learned orderings exceeded the random mean. All five methods converged to **852/864 (98.61%)**, leaving 12 faults undetected by this pool.

![Held-out distinct-fault coverage across prefix budgets](../results/c432_ranking_coverage.png)

## Measured time to coverage

Cells give **patterns / median online seconds**. The targets require at least 778, 821 and 847 distinct faults, respectively. An unreachable target is recorded as `null` in the JSON. All three were attained here.

| Method | 90% | 95% | 98% |
| --- | ---: | ---: | ---: |
| Random (seed 0) | 57 / 0.059 s | 250 / 0.258 s | 724 / 0.755 s |
| Ridge | 124 / 0.259 s | 185 / 0.323 s | 242 / 0.383 s |
| Random forest | 124 / 0.284 s | 199 / 0.380 s | 255 / 0.438 s |
| PCA + ridge | 122 / 0.255 s | 191 / 0.326 s | 209 / 0.344 s |
| SPE | 79 / 0.210 s | 112 / 0.244 s | 186 / 0.320 s |

On this arm64 Mac with Python 3.12.16, common parsing and universe preparation took 0.0019 s. One-time development labeling took 1.038 s. Topology preparation took 0.0002 s and healthy feature extraction plus matrix assembly took 0.125 s. Validation search took 0.707 s across the three grids. The four final fits took 0.089 s combined. Computing all held-out labels for evaluation took 1.072 s separately.

Each learned method paid for its own topology preparation, feature extraction and matrix assembly on the entire new pool, scoring, ordering and prefix simulation. Random paid for ordering and prefix simulation. Three full replays rotated the method order. Each of the 15,000 replayed detection sets matched its original test label. ID conversion for equality checks, coverage bookkeeping, file I/O, input generation, common setup and offline costs are outside the online timer. Every random runtime is paired with seed 0's own coverage curve.

Random seed 0 reached 90% fastest. SPE had the lowest median online time at 95% and 98% in these replays. The raw three readings at 98% were 0.319, 0.322, 0.320 s for SPE and 0.743, 0.755, 0.755 s for random seed 0. The random coverage range describes permutation variation. The timings describe this machine, implementation and pool. Neither supplies a confidence interval or a general end-to-end speedup.

![Component-accounted online runtime versus simulated prefix](../results/c432_ranking_runtime.png)

## Reproduce and inspect

From the repository root in the locked Python 3.12 environment, run

```bash
.venv/bin/python scripts/run_ranking_experiment.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/04_ml_ranking_experiment.ipynb
```

The CLI regenerates the full experiment, both figures and the summary. Notebook 04 verifies source hashes and walks through those measurements, including a hand calculation of SPE. The summary records all validation trials, source and dataset fingerprints, raw phase totals and target times. Both development and held-out labels, the pre-label freeze, full coverage curves and raw prefix timings can be regenerated under `data/processed/c432_ranking_v1/`. Run-specific timing hashes change on reruns. [Executed notebook](../notebooks/04_ml_ranking_experiment.ipynb) · [Machine-readable summary](../results/c432_ranking_summary.json)

This experiment evaluates unseen patterns on one circuit. Multi-circuit validation, independently defined rare-fault coverage and hardware measurements remain open. Keep c499 and c1355 together for later validation and reserve c1908 for the final unseen-circuit evaluation.
