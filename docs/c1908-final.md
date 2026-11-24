# c1908 final held-out experiment

Two frozen models delivered different gains on c1908. The rare-fault logistic classifier led on both total and rare coverage through the first 250 patterns in **each of the five pools**, exceeding all 30 random orders and input diversity on both measures. Ridge was the only method to clear the prespecified engineering criterion at 95% of pool-achievable total coverage. Its input-only ranking used **22.5% fewer patterns and 21.4% less wall time** than timed random seed 0 on the five-pool means.

## Early total and rare coverage

The primary endpoint is the mean percentage of the full c1908 fault universe detected after each prefix of 1 through 250 simulated patterns. Rare coverage uses the same prefixes and the independently defined rare set. Each of the five disjoint uniform pools contributes equally. The 30-order random mean averages 30 shuffles of each pool. Random seed 0 is reported separately because its own order was timed.

| Method | Total coverage, 1–250 | Rare coverage, 1–250 | Total faults at 50 | Rare faults at 50 | Wall / CPU seconds at 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random, 30-order mean | 75.44% | 20.90% | 2,656.0 | 79.2 | — |
| Random, timed seed 0 | 76.45% | 24.29% | 2,709.4 | 106.0 | 0.317 / 0.316 |
| Input diversity | 75.17% | 17.88% | 2,746.8 | 90.2 | 0.331 / 0.330 |
| Ridge | 79.14% | 30.69% | 2,821.8 | 131.6 | 0.332 / 0.332 |
| Shallow tree | 77.18% | 25.60% | 2,796.8 | 130.6 | 0.317 / 0.317 |
| Rare logistic | 84.96% | 49.87% | 3,137.6 | 325.8 | 0.912 / 0.910 |

The rare classifier’s paired advantage over the random mean ranged from **7.58 to 10.63 percentage points** in total coverage area and **22.00 to 33.53 points** in rare coverage area across pools. At 50 simulated patterns it found 325.8 distinct rare faults on average, compared with 79.2 for random and 90.2 for input diversity. Its full-feature extraction took a mean of 0.566 wall seconds per 1,000-pattern pool (mean of the per-pool component medians). At a fixed 50-pattern budget, that made it the slowest method.

![Mean distinct total and rare coverage at fixed budgets across five held-out c1908 pools](../results/c1908_final_coverage.png)

Each cell below gives the primary total coverage area and the corresponding rare coverage area, in percent. Seeds are shown in full. Coverage and timing at all eight fixed budgets and each pool’s paired differences against random and diversity are in the [complete results](../results/c1908_final_summary.json).

| Pool seed | Random mean | Input diversity | Ridge | Shallow tree | Rare logistic |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19081001 | 75.5 / 20.6 | 79.5 / 25.1 | 80.6 / 32.1 | 79.5 / 33.8 | 86.0 / 52.8 |
| 19081002 | 75.5 / 20.9 | 70.9 / 10.7 | 77.4 / 27.8 | 76.9 / 21.1 | 84.1 / 48.7 |
| 19081003 | 76.1 / 22.5 | 75.1 / 15.0 | 81.8 / 38.1 | 78.0 / 25.2 | 86.7 / 56.0 |
| 19081004 | 75.1 / 21.7 | 77.4 / 23.4 | 79.2 / 33.6 | 75.3 / 25.5 | 85.3 / 51.1 |
| 19081005 | 75.1 / 18.8 | 72.9 / 15.2 | 76.7 / 21.9 | 76.2 / 22.4 | 82.7 / 40.8 |

## Runtime at matched coverage

The prespecified engineering criterion requires at least 10% fewer patterns to reach 95% of each pool’s achievable total coverage and positive mean wall-time savings against timed random seed 0. The comparison uses the ratio of five-pool mean pattern counts. Each pool’s time is the median of its three replays at the actual first crossing, including overshoot. This pool-relative target can be determined retrospectively after the full candidate pool is evaluated.

| Method | Mean patterns | Mean wall seconds | Mean CPU seconds | Fewer patterns vs seed 0 | Wall seconds saved | Meets criterion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random, timed seed 0 | 499.6 | 3.218 | 3.214 | +0.0% | +0.000 | No |
| Input diversity | 515.6 | 3.307 | 3.302 | -3.2% | -0.089 | No |
| Ridge | 387.4 | 2.528 | 2.525 | +22.5% | +0.689 | Yes |
| Shallow tree | 450.8 | 2.908 | 2.904 | +9.8% | +0.310 | No |
| Rare logistic | 493.2 | 3.732 | 3.726 | +1.3% | -0.514 | No |

Ridge reached this target sooner than timed random in every pool. The tree reduced mean wall time but its 9.8% reduction in patterns fell short of the fixed 10% cutoff. For a different objective, reaching half of all 857 rare faults, the rare classifier was fastest on the five-pool mean at 100.4 patterns and 1.231 s, versus 340.8 patterns and 2.186 s for timed random and 389.6 patterns and 2.498 s for diversity.

Each cell below pairs the number of patterns to the same 95%-of-pool target with the median wall seconds actually paid. The untimed random column shows the median and full observed range of pattern counts across all 30 random orders of that pool.

| Seed | Random median [range] | Timed seed 0 | Input diversity | Ridge | Shallow tree | Rare logistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19081001 | 543.5 [393–700] | 494 / 3.200 | 549 / 3.522 | 435 / 2.832 | 397 / 2.542 | 527 / 3.920 |
| 19081002 | 510 [353–711] | 482 / 3.069 | 606 / 3.864 | 370 / 2.401 | 441 / 2.867 | 516 / 3.875 |
| 19081003 | 521.5 [394–690] | 536 / 3.494 | 537 / 3.469 | 315 / 2.050 | 513 / 3.302 | 458 / 3.504 |
| 19081004 | 509.5 [361–769] | 461 / 2.948 | 424 / 2.700 | 352 / 2.315 | 414 / 2.673 | 447 / 3.446 |
| 19081005 | 533 [379–747] | 525 / 3.379 | 462 / 2.979 | 465 / 3.044 | 489 / 3.155 | 518 / 3.913 |

The absolute targets below use all modeled faults or all primary rare faults, including any that the five pools miss. Each entry gives mean patterns / mean wall seconds for the pools that reached the target, followed by the number of pools. The JSON records every unreachable crossing explicitly.

| Method | 95% absolute total | 98% absolute total | 50% absolute rare | 90% absolute rare |
| --- | ---: | ---: | ---: | ---: |
| Random, timed seed 0 | 848.0 / 5.483 (2/5) | Unreached (0/5) | 340.8 / 2.186 (5/5) | Unreached (0/5) |
| Input diversity | 798.0 / 5.111 (2/5) | Unreached (0/5) | 389.6 / 2.498 (5/5) | Unreached (0/5) |
| Ridge | 609.0 / 3.959 (2/5) | Unreached (0/5) | 267.8 / 1.757 (5/5) | Unreached (0/5) |
| Shallow tree | 745.0 / 4.798 (2/5) | Unreached (0/5) | 305.8 / 1.959 (5/5) | Unreached (0/5) |
| Rare logistic | 661.0 / 4.819 (2/5) | Unreached (0/5) | 100.4 / 1.231 (5/5) | Unreached (0/5) |

## Prediction and reference rarity

Each candidate stayed in the evaluation pool regardless of its prediction or actual detection count. The regressors use clipped fractions for mean absolute error (MAE) and raw scores for Spearman correlation. The rare logistic classifier ranks by its original positive-class score. Average precision (AP) accounts for ties. The lower-total group includes every positive at or below its pool’s median total detection count.

| Pool seed | Ridge MAE / Spearman | Tree MAE / Spearman | Prevalence / model AP | Model precision / recall at 50 | Lower-total positives retrieved at 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19081001 | 0.064 / 0.175 | 0.064 / 0.069 | 26.3% / 0.375 | 58.0% / 11.0% | 8 / 78 |
| 19081002 | 0.064 / 0.074 | 0.063 / 0.069 | 26.5% / 0.339 | 54.0% / 10.2% | 15 / 81 |
| 19081003 | 0.063 / 0.144 | 0.063 / 0.073 | 25.6% / 0.373 | 58.0% / 11.3% | 5 / 67 |
| 19081004 | 0.064 / 0.183 | 0.064 / 0.106 | 26.2% / 0.400 | 62.0% / 11.8% | 12 / 84 |
| 19081005 | 0.064 / 0.140 | 0.063 / 0.112 | 28.3% / 0.324 | 42.0% / 7.4% | 11 / 82 |

The independent 4,096-vector reference found 857 rare faults using the frozen 1–20 observation rule. It never detected 30 modeled faults. The following sensitivity check keeps the original five sets of rankings fixed and changes only the evaluator’s rarity definition. Entries give mean rare coverage through 250 patterns.

| Reference detections | Rare faults | Random mean | Input diversity | Ridge | Shallow tree | Rare logistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–10 | 648 | 16.55% | 13.21% | 26.25% | 21.48% | 48.56% |
| 1–20 | 857 | 20.90% | 17.88% | 30.69% | 25.60% | 49.87% |
| 1–40 | 1134 | 30.35% | 28.69% | 40.89% | 34.71% | 59.44% |

In seed order, the five complete pools covered 3671, 3619, 3698, 3624, 3555 distinct modeled faults. They found 723, 688, 752, 682, 626 primary rare faults and 19, 3, 17, 13, 0 reference-unobserved faults. All orderings share the ceiling of their own pool.

## Measurement and reproduction

The original USC BENCH bytes were pinned before parsing. Independent native Icarus Verilog checked the healthy circuit and all 3,816 uncollapsed stem/branch faults on both extremes and 16 fixed validation vectors. The serial and deductive Python engines each matched all 68,706 complete output-vector comparisons. The raw circuit has 33 inputs, 25 outputs and 880 parsed gates. [Source and checksum](../data/README.md) · [Independent validation](../results/c1908_fault_validation.json)

The original model manifest, sources, fitted pipeline bytes and final protocol were verified against the pre-unsealing freeze. All five pools’ original inputs, classifier and regression scores, five deployment orders and 30 random orders were saved before acquiring any final candidate labels or reference rarity observations. All 9,114 validation, reference and candidate vectors were unique and disjoint. No model was refitted or calibrated. [Frozen design](../configs/c1908_final_v1.json) · [Development fits](development-freeze.md)

Each of the 75 rotating single-threaded replays regenerated the candidate pool, recomputed its selector and simulated all 1,000 patterns in the frozen order. Every complete detected-fault set matched the offline matrix. Online wall and process CPU times include candidate generation, any topology and feature preparation, scoring, ordering and prefix simulation. Diversity pays for each Hamming selection only when that prefix is requested. File I/O, reference acquisition, validation, equality checks and reporting are outside the deployment timers. The simulator is deductive. The number of detector calls is a software workload measure.

The final reference acquisition and mask construction took 27.69 wall seconds and 27.65 CPU seconds. The separate five-pool matrix acquisition took 34.18 wall seconds and 34.01 CPU seconds. Previously recorded development costs included 37.99 wall seconds for rarity references, 18.50 for the final training-label audit, 0.545 for final grouped tuning, and 0.045 for the three final model fits. The machine-readable results include the runtime environment, raw artifact hashes, per-pool startup and simulation costs, and CPU as well as wall time at the fixed budgets and targets.

From the repository root, run the commands below in the locked Python environment with Icarus Verilog available. Use a new bulk output directory to preserve the original run. Point the summarizer at that directory when reproducing with an alternate path.

```bash
.venv/bin/python scripts/validate_c1908.py
.venv/bin/python scripts/run_c1908.py --output /tmp/dft-c1908-reproduction
.venv/bin/python scripts/summarize_c1908.py --input /tmp/dft-c1908-reproduction --output /tmp/dft-c1908-reproduction.json
.venv/bin/python scripts/plot_c1908.py
```

The plot uses the checked-in final summary. Under `data/processed/c1908_final_v1/` the original run retains the pre-label freeze, reference inputs and per-vector masks, held-out labels, selection traces and raw timing pairs. Deterministic detection and rank evidence can be reproduced from the tracked sources. Wall and CPU timings vary between runs. These results apply to one previously unseen circuit and the five fixed uniform candidate pools.
