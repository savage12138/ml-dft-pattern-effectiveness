# Input diversity and fault-fraction regression across circuits

Input diversity exceeded the 30-shuffle random mean at 50 patterns on c432, c880 and c1355. On c499 it covered 704 faults versus the random mean of 775.53. All four diversity results at that budget fell within their circuit's observed random range. Fraction-target ridge fell below the random mean on all four circuits. The shallow tree exceeded it on c880 and c499.

## Coverage and runtime at 50 patterns

Distinct faults are counted separately in each circuit's complete stem-and-branch universe. Each row uses the same 1,000 held-out inputs as the previous cross-circuit study. Random means and ranges describe 30 shuffles of each pool.

| Circuit | Universe | Random mean [min–max] | Random seed 0 | Input diversity | Fraction ridge | Fraction tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | 864 | 742.93 [669–775] | 750 | 757 | 586 | 705 |
| c880 | 1760 | 1498.27 [1425–1567] | 1519 | 1534 | 1496 | 1544 |
| c499 | 998 | 775.53 [703–834] | 774 | 704 | 607 | 779 |
| c1355 | 2710 | 2174.73 [2045–2287] | 2213 | 2237 | 1640 | 2078 |

Median online seconds to simulate the selected 50 patterns, from three rotating full-pool replays per method.

| Circuit | Random seed 0 | Input diversity | Fraction ridge | Fraction tree |
| --- | ---: | ---: | ---: | ---: |
| c432 | 0.051 | 0.054 | 0.179 | 0.177 |
| c880 | 0.124 | 0.124 | 0.401 | 0.400 |
| c499 | 0.071 | 0.073 | 0.227 | 0.228 |
| c1355 | 0.206 | 0.204 | 0.608 | 0.579 |

## First passage to target coverage

Cells give **patterns / median online seconds**. Targets require rounding up to a whole number of distinct faults. Only random seed 0 was timed. All three raw timing measurements for every attainable target are in the [compact results](../results/diversity_fraction_summary.json).

| Circuit | Coverage target | Random seed 0 | Input diversity | Fraction ridge | Fraction tree |
| --- | ---: | ---: | ---: | ---: | ---: |
| c432 | 90% | 76 / 0.078 | 67 / 0.071 | 177 / 0.312 | 70 / 0.196 |
| c432 | 95% | 299 / 0.304 | 90 / 0.096 | 252 / 0.389 | 117 / 0.244 |
| c432 | 98% | 601 / 0.632 | 229 / 0.241 | 344 / 0.484 | 191 / 0.319 |
| c880 | 90% | 90 / 0.264 | 89 / 0.220 | 75 / 0.461 | 97 / 0.514 |
| c880 | 95% | 322 / 0.839 | 172 / 0.425 | 153 / 0.689 | 282 / 1.005 |
| c880 | 98% | 449 / 1.156 | 300 / 0.784 | 283 / 1.008 | 542 / 1.646 |
| c499 | 90% | 142 / 0.202 | 147 / 0.246 | 407 / 0.762 | 143 / 0.360 |
| c499 | 95% | 256 / 0.366 | 230 / 0.366 | 511 / 0.909 | 318 / 0.606 |
| c499 | 98% | 637 / 0.947 | 597 / 0.888 | 697 / 1.174 | 637 / 1.088 |
| c1355 | 90% | 188 / 0.819 | 183 / 0.792 | 647 / 3.146 | 173 / 1.113 |
| c1355 | 95% | 484 / 2.111 | 630 / 2.744 | 727 / 3.509 | 402 / 2.099 |
| c1355 | 98% | Unreached | Unreached | Unreached | Unreached |

Among the four timed methods, input diversity reached 98% fastest on all three circuits whose pools could reach that target. On c880 it used 300 patterns, fewer than any of the 30 random shuffles (344–969). On c499 it needed 597, more than the random median of 525, although fewer than the timed seed zero. At 95% on c1355, diversity took 2.744 s versus 2.111 s for random seed zero. The observed advantage depends on both circuit and stopping target.

The random median pattern counts to 98% were 317 on c432, 660.5 on c880, and 525 on c499. Seed 0 took 601, 449, and 637 patterns, respectively. No ordering of the c1355 pool reached 98%. Comparisons with measured random time therefore refer to those particular permutations.

## What changed in the supervised models

The target for a candidate is its number of distinct detected faults divided by the entire fault universe of its own circuit. Normalizing before pooling rows prevents a large circuit from producing larger training labels simply because its denominator is larger. To compare with the earlier ridge experiment on exactly the same inputs, the table shows distinct faults after 50 patterns. The two ridge runs each chose regularization using their eligible training families.

| Circuit | Count-target ridge | Fraction-target ridge | Difference (faults) |
| --- | ---: | ---: | ---: |
| c432 | 575 | 586 | 11 |
| c880 | 1495 | 1496 | 1 |
| c499 | 637 | 607 | -30 |
| c1355 | 1535 | 1640 | 105 |

The tree is a single shallow decision tree as specified in the proposal. The previous study used a random forest, so a difference between their results cannot isolate the effect of target normalization.

| Outer holdout | Training circuits | Ridge α | Tree depth | Tree min leaf | Tuning (s) | Refit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | c880, c499, c1355 | 100 | 2 | 10 | 0.213 | 0.007 |
| c880 | c432, c499, c1355 | 100 | 2 | 10 | 0.156 | 0.006 |
| c499+c1355 | c432, c880 | 0.1 | 2 | 10 | 0.106 | 0.005 |

The nested selection rule used mean distinct coverage at validation budgets 10, 25, 50 and 100. It weighted circuits within a family equally, then families equally. Ties used the lower fraction RMSE and then declared grid order. Each model learned its column mask, scaler and regressor from fitting rows only. Refit used all eligible outer training rows. The two related circuits always shared a fold at both validation levels. c1908 remains reserved for a single final evaluation. [Fixed settings](../configs/diversity_fraction_v1.json) · [Original family splits, seeds and validation procedure](cross-circuit.md)

Per-pattern MAE uses fractions clipped to [0, 1]. Spearman correlation and descending-score ranks use raw predictions. Exact ties use the same seeded random priority as the original ranking experiment.

| Circuit | Ridge MAE | Ridge Spearman | Tree MAE | Tree Spearman |
| --- | ---: | ---: | ---: | ---: |
| c432 | 0.085 | 0.683 | 0.031 | Undefined |
| c880 | 0.128 | -0.304 | 0.043 | -0.037 |
| c499 | 0.102 | -0.195 | 0.033 | Undefined |
| c1355 | 0.171 | -0.511 | 0.037 | 0.013 |

On c432 and c499 the selected tree assigned the same predicted fraction to every candidate. Its entire ordering on those two circuits therefore came from the seeded tie priority. In particular, the small c499 margin over the random mean at 50 patterns supplies no evidence of discrimination by the tree.

## How input diversity and online timing work

Diversity chooses the first input in the seeded priority list (seed 2026112401). It then chooses the candidate farthest from its nearest selected input, breaking exact ties by that same list. Distance is the fraction of input bits that differ. Since all vectors within a circuit have the same width, ordering integer Hamming distances gives exactly the same choices. All candidates remain in the permutation, including duplicate vectors if present.

Diversity pays for packing and prioritizing the pool at its first choice, followed by the distance updates needed through the requested prefix. Regression pays for topology preparation, healthy features and matrix assembly for all 1,000 candidates, prediction, and full ordering. Random pays for shuffling. Each method also pays for the detector calls in its own prefix. Selection and simulation components are clocked separately and summed. Displayed times exclude offline training, reference-label acquisition, file I/O, coverage bookkeeping and replay equality checks.

This follow-up reuses previously examined development-family pools to provide paired comparisons. All four new ordering snapshots were frozen before this run generated their evaluation labels. The pool is the observational unit for each circuit. Thirty shuffles and three timing replays characterize ordering and machine variation, respectively.

## Reproduction

From the repository root in the locked Python 3.12 environment, run `.venv/bin/python scripts/run_diversity_fraction.py`. The driver regenerates the historical training and evaluation candidates from verified sources and seeds. It checks training matrix and complete label fingerprints, exact random coverage statistics and every replayed full detection set. The compact results retain all eight reporting budgets, 90/95/98% targets, nested trial metrics, offline costs and source hashes. The ignored directory `data/processed/diversity_fraction_v1/<circuit>/` contains the frozen scores and permutations, evaluation labels, per-choice diversity costs, and raw paired detector times.
