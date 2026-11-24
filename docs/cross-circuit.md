# Cross-circuit ranking on four ISCAS-85 development circuits

At a budget of **50 patterns**, random ordering averaged higher coverage than every learned method on c432, c880 and c1355. Random forest led on c499 with **815/998 faults**, compared with a random mean of **775.53**. SPE's high-target advantage in the earlier within-c432 replication did not carry across the held-out families.

Each outer fold ranks 1,000 fresh input vectors on a circuit whose entire family was excluded from fitting and tuning. The c499 and c1355 implementations always move together. This is development-family validation on three families. The reserved final circuit c1908 remains sealed.

## Distinct coverage after 50 patterns

Each cell counts distinct detected fault IDs. Random mean and range summarize 30 shuffles of the same held-out pool. A fault observed on two circuits counts only within its own circuit.

| Circuit | Faults | Random mean [range] | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE | Full pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | 864 | 742.93 [669–775] | 750 | 575 | 661 | 587 | 615 | 854 |
| c880 | 1760 | 1498.27 [1425–1567] | 1519 | 1495 | 1473 | 1458 | 1359 | 1743 |
| c499 | 998 | 775.53 [703–834] | 774 | 637 | 815 | 697 | 554 | 990 |
| c1355 | 2710 | 2174.73 [2045–2287] | 2213 | 1535 | 1767 | 1556 | 646 | 2654 |

The corresponding percentages use each circuit's full uncollapsed stem-and-branch fault universe, including faults missed by the pool.

| Circuit | Random mean | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| c432 | 85.99 | 66.55 | 76.50 | 67.94 | 71.18 |
| c880 | 85.13 | 84.94 | 83.69 | 82.84 | 77.22 |
| c499 | 77.71 | 63.83 | 81.66 | 69.84 | 55.51 |
| c1355 | 80.25 | 56.64 | 65.20 | 57.42 | 23.84 |

## Online runtime

At the same budget of 50 simulations, median online seconds across three ordered replays were

| Circuit | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| c432 | 0.053 | 0.182 | 0.182 | 0.180 | 0.180 |
| c880 | 0.125 | 0.404 | 0.402 | 0.403 | 0.403 |
| c499 | 0.071 | 0.224 | 0.228 | 0.226 | 0.227 |
| c1355 | 0.242 | 0.580 | 0.580 | 0.576 | 0.573 |

The table below gives **patterns / median online seconds** at each first coverage crossing. Reaching a target requires rounding the target fraction of the full circuit universe upward to a whole fault. A missing crossing is stored as JSON null.

| Circuit | Target | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | 90% | 76 / 0.080 | 191 / 0.335 | 107 / 0.242 | 108 / 0.241 | 199 / 0.339 |
| c432 | 95% | 299 / 0.310 | 255 / 0.404 | 187 / 0.323 | 162 / 0.299 | 258 / 0.400 |
| c432 | 98% | 601 / 0.624 | 355 / 0.509 | 530 / 0.677 | 252 / 0.394 | 302 / 0.446 |
| c880 | 90% | 90 / 0.224 | 80 / 0.478 | 97 / 0.519 | 93 / 0.510 | 185 / 0.740 |
| c880 | 95% | 322 / 0.832 | 147 / 0.685 | 559 / 1.697 | 329 / 1.131 | 276 / 0.998 |
| c880 | 98% | 449 / 1.141 | 298 / 1.053 | 824 / 2.391 | 816 / 2.365 | 451 / 1.476 |
| c499 | 90% | 142 / 0.199 | 375 / 0.680 | 137 / 0.352 | 195 / 0.433 | 311 / 0.596 |
| c499 | 95% | 256 / 0.367 | 502 / 0.893 | 458 / 0.844 | 384 / 0.733 | 432 / 0.793 |
| c499 | 98% | 637 / 0.940 | 654 / 1.112 | 557 / 0.983 | 843 / 1.392 | 631 / 1.076 |
| c1355 | 90% | 188 / 0.819 | 645 / 3.137 | 147 / 1.032 | 202 / 1.223 | 783 / 3.747 |
| c1355 | 95% | 484 / 2.097 | 713 / 3.464 | 363 / 1.980 | 526 / 2.611 | 897 / 4.227 |
| c1355 | 98% | Unreached | Unreached | Unreached | Unreached | Unreached |

The fastest measured method to 98% was PCA + ridge on c432, ridge on c880, and random seed 0 on c499. The c499 forest needed 80 fewer patterns than seed 0, but took 0.983 s versus 0.940 s after including all-pool overhead. The full c1355 pool found **2,654/2,710 (97.93%)**, two faults short of the 2,656 needed for 98%. Reordering the same pool cannot reach that target.

Each learned method pays for topology preparation, healthy features and matrix assembly for all 1,000 candidates, scoring, tie resolution and ordering, plus deductive simulation through its selected prefix. Random pays for its own shuffle and prefix simulation. Each of the three repetitions rotates method execution order and checks every resulting full fault set against its saved label outside the detector timer. Input generation, file I/O, coverage bookkeeping, equality checks, shared setup, offline training and evaluation-only labels are excluded. These are measured software times on one arm64 Mac.

### Variation among random permutations

Only seed 0 was timed. To put those times in context, these are the pattern counts to reach 98% across the 30 random orders. Rank 1 means the fewest patterns. The observed ranges describe ordering variation on the same pool.

| Circuit | Seed 0 | Random median | Random range | Seed 0 rank of 30 |
| --- | ---: | ---: | ---: | ---: |
| c432 | 601 | 317.0 | 185–697 | 28 |
| c880 | 449 | 660.5 | 344–969 | 4 |
| c499 | 637 | 525.0 | 319–675 | 26 |
| c1355 | Unreached | Unreached | Unreached | — |

## Training and validation protocol

Each circuit contributed 1,000 separate training candidates and 1,000 fresh outer evaluation candidates. The original c432 training features and complete labels matched their published SHA-256 fingerprints. Candidate generation used independent fixed seeds per pool. Input identities were checked before label joins and outer evaluation vectors were disjoint from training and independent simulator-check inputs. Each new circuit passed native-Verilog comparisons against both Python engines on two extreme and 16 independently seeded reference vectors. The existing c432 evidence covers 66 inputs. [Acquisition and validation evidence](../data/README.md#cross-circuit-development-benchmarks)

For each outer holdout, we searched the original ridge, random forest and PCA-plus-ridge grids using **only the remaining two families**. Inner training used one eligible family and validation used the other, in both directions. Each trial ranked validation candidates within their own circuit. Selection maximized mean distinct full-universe coverage at 10, 25, 50 and 100 patterns. We averaged first across budgets, then circuits within a family, then families equally. Ties favored lower analogously averaged count RMSE, then the earlier grid entry. Training itself pooled candidate rows equally. Every learned transformation used only fitting rows. The supervised target was the complete per-pattern fault count. SPE used a fixed 95% retained-variance rule and no labels.

After selection, each supervised model was refitted on all eligible outer training rows. All four held-circuit evaluation snapshots, including the 30 shuffle permutations per circuit, were saved before generating any outer evaluation labels. The same fold-specific models were reused for the rotating timing replays. [Fixed seeds and protocol](../configs/cross_circuit_v1.json)

| Held out | Training circuits | Ridge α | Forest trees/depth/min leaf | PCA variance/α | Components PCA + ridge/SPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| c432 | c880, c499, c1355 | 100 | 50 / 4 / 2 | 0.9 / 1 | 3 / 4 |
| c880 | c432, c499, c1355 | 10 | 50 / 8 / 10 | 0.9 / 100 | 4 / 5 |
| c499+c1355 | c432, c880 | 0.1 | 50 / 8 / 2 | 0.95 / 1 | 5 / 5 |

### Offline costs

Setup includes netlist parsing, universe enumeration and validation evidence checks. All entries are elapsed seconds. Development features include topology preparation and matrix assembly. Full held-out labeling is used only to evaluate the frozen rankings.

| Circuit | Setup + evidence | Development features | Development labels | Evaluation-only labels |
| --- | ---: | ---: | ---: | ---: |
| c432 | 0.003 | 0.125 | 1.027 | 1.062 |
| c880 | 0.004 | 0.274 | 2.609 | 2.670 |
| c499 | 0.006 | 0.155 | 1.533 | 1.551 |
| c1355 | 0.006 | 0.370 | 4.331 | 4.427 |

| Outer holdout | Inner search (s) | Outer refit (s) |
| --- | ---: | ---: |
| c432 | 4.115 | 0.186 |
| c880 | 3.695 | 0.250 |
| c499+c1355 | 2.080 | 0.194 |

## Reproduce and audit

From the repository root, with the project Python 3.12 environment and Icarus Verilog available, run

```bash
shasum -a 256 -c data/raw/SHA256SUMS -c data/raw/SHA256SUMS.cross-circuit
.venv/bin/python scripts/validate_cross_circuits.py
.venv/bin/python scripts/run_cross_circuit.py
.venv/bin/python -m pytest -q
.venv/bin/ruff check src scripts tests notebooks
```

The [machine-readable results](../results/cross_circuit_summary.json) contain the eight coverage budgets, validation trials, count diagnostics, three individual target timings, runtime components and source and artifact hashes. Regenerable training labels, pre-label freezes and full detector-replay time curves are under `data/processed/cross_circuit_v1/<circuit>/`. Timing values and the hashes of files that include them vary by run.

### All fixed budgets

| c432 budget | Random mean | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 107.67 | 84 | 169 | 64 | 179 | 169 |
| 10 | 430.53 | 395 | 281 | 388 | 351 | 337 |
| 25 | 633.20 | 651 | 444 | 586 | 464 | 454 |
| 50 | 742.93 | 750 | 575 | 661 | 587 | 615 |
| 100 | 802.80 | 787 | 659 | 765 | 761 | 655 |
| 250 | 838.47 | 818 | 819 | 825 | 842 | 817 |
| 500 | 850.67 | 835 | 851 | 843 | 853 | 853 |
| 1000 | 854.00 | 854 | 854 | 854 | 854 | 854 |

| c880 budget | Random mean | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 346.93 | 437 | 248 | 313 | 258 | 461 |
| 10 | 1158.40 | 1160 | 750 | 1081 | 1011 | 938 |
| 25 | 1381.23 | 1461 | 1117 | 1298 | 1350 | 1214 |
| 50 | 1498.27 | 1519 | 1495 | 1473 | 1458 | 1359 |
| 100 | 1588.77 | 1605 | 1633 | 1593 | 1601 | 1462 |
| 250 | 1673.77 | 1664 | 1722 | 1645 | 1662 | 1666 |
| 500 | 1710.43 | 1726 | 1741 | 1667 | 1686 | 1730 |
| 1000 | 1743.00 | 1743 | 1743 | 1743 | 1743 | 1743 |

| c499 budget | Random mean | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 186.43 | 156 | 96 | 334 | 230 | 168 |
| 10 | 538.03 | 545 | 406 | 691 | 399 | 293 |
| 25 | 682.83 | 722 | 504 | 758 | 623 | 394 |
| 50 | 775.53 | 774 | 637 | 815 | 697 | 554 |
| 100 | 862.67 | 854 | 682 | 869 | 790 | 662 |
| 250 | 948.40 | 948 | 815 | 918 | 924 | 846 |
| 500 | 976.43 | 972 | 948 | 962 | 960 | 954 |
| 1000 | 990.00 | 990 | 990 | 990 | 990 | 990 |

| c1355 budget | Random mean | Random (seed 0) | Ridge | Forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 406.17 | 790 | 240 | 373 | 296 | 314 |
| 10 | 1357.73 | 1604 | 1034 | 925 | 1055 | 545 |
| 25 | 1915.37 | 1961 | 1361 | 1022 | 1228 | 554 |
| 50 | 2174.73 | 2213 | 1535 | 1767 | 1556 | 646 |
| 100 | 2346.60 | 2363 | 1647 | 2344 | 2107 | 862 |
| 250 | 2489.60 | 2474 | 2060 | 2554 | 2471 | 1807 |
| 500 | 2586.63 | 2584 | 2108 | 2602 | 2565 | 1996 |
| 1000 | 2654.00 | 2654 | 2654 | 2654 | 2654 | 2654 |
