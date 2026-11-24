# Fixed-model c432 replication on five fresh pools

At 50 patterns, the three count regressors covered fewer distinct faults than the 30-order random mean on every pool. SPE exceeded that mean on four of five pools. Averaged equally across pools, SPE covered **742.60** faults and random ordering covered **744.65**. At 98% coverage, **SPE was fastest on three pools and PCA + ridge on two** among the five timed methods.

## Coverage after 50 patterns

Entries count distinct faults out of the full 864-fault universe. The random mean averages permutations of the same 1,000 inputs. Each learned column uses one frozen ordering per pool.

| Pool seed | Random mean (30) | Random seed 0 | Ridge | Random forest | PCA + ridge | SPE | Full pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261125 | 742.77 | 765 | 656 | 652 | 677 | 747 | 852 |
| 20261126 | 743.63 | 730 | 682 | 626 | 697 | 712 | 853 |
| 20261127 | 746.30 | 727 | 662 | 609 | 644 | 748 | 854 |
| 20261128 | 740.93 | 711 | 605 | 592 | 618 | 744 | 853 |
| 20261129 | 749.63 | 730 | 706 | 659 | 721 | 762 | 853 |

## First prefix reaching 98% coverage

Each cell gives **patterns / seconds** to reach at least 847 of 864 distinct faults. Seconds are the median of three component-accounted online replays of the same permutation. Every learned method paid for healthy feature preparation on all 1,000 candidates, scoring, ordering and simulation of the selected prefix. Random paid for shuffling and prefix simulation. Offline training, shared setup, evaluation labels, coverage bookkeeping, equality checks and file I/O are excluded.

| Pool seed | Random seed 0 | Ridge | Random forest | PCA + ridge | SPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20261125 | 472 / 0.484 | 299 / 0.439 | 332 / 0.477 | 239 / 0.397 | 231 / 0.367 |
| 20261126 | 614 / 0.626 | 346 / 0.485 | 520 / 0.692 | 224 / 0.370 | 207 / 0.339 |
| 20261127 | 454 / 0.461 | 212 / 0.354 | 239 / 0.383 | 187 / 0.327 | 217 / 0.358 |
| 20261128 | 679 / 0.698 | 238 / 0.380 | 329 / 0.479 | 226 / 0.373 | 493 / 0.633 |
| 20261129 | 595 / 0.614 | 316 / 0.460 | 261 / 0.405 | 312 / 0.458 | 161 / 0.298 |

On seed 20261128, SPE needed 493 patterns, close to the random median of 489.5. PCA + ridge reached the same target in 226. On the other four pools, SPE reached 98% in fewer patterns than every one of the 30 random orderings on the same pool.

## Where random seed 0 fell among all 30 shuffles

Rank 1 means the most distinct faults at 50 patterns, or the fewest patterns to 98%. The range and median include seed 0. No seed-zero comparison was tied. Only seed 0 was timed.

| Pool seed | Seed 0 faults at 50 (rank) | Random median at 50 [min–max] | Seed 0 patterns to 98% (rank) | Random median to 98% [min–max] |
| --- | ---: | ---: | ---: | ---: |
| 20261125 | 765 (5/30) | 741.5 [698–784] | 472 (17/30) | 438.5 [240–736] |
| 20261126 | 730 (21/30) | 749.5 [699–791] | 614 (30/30) | 352 [230–614] |
| 20261127 | 727 (25/30) | 746 [706–797] | 454 (20/30) | 389 [234–628] |
| 20261128 | 711 (30/30) | 739.5 [711–775] | 679 (23/30) | 489.5 [265–996] |
| 20261129 | 730 (26/30) | 748.5 [702–790] | 595 (19/30) | 508.5 [172–962] |

Seed 0 required more patterns than the random median on all five fresh pools. For context, its 724 patterns on the original holdout ranked 29th of 30, with a median of 535.5 and a range of 273–836. The seed-zero timing comparison therefore uses a relatively slow-to-cover permutation on these pools. The five pools are the independent candidate populations. The 30 shuffles per pool measure ordering variation on shared inputs.

## Reproduction and checks

From the repository root, run `.venv/bin/python scripts/repeat_c432.py` in the locked Python 3.12 environment. The driver reads the selected settings, full-development label and matrix fingerprints, original snapshot hash, and protocol from the [baseline summary](../results/c432_ranking_summary.json). It reconstructs the original deployed models once, using the original development pool and seed. Scoring the original holdout exactly reproduced the archived snapshot bytes, including every score, ordering, and input identity. The same four fitted objects then scored all five new pools without further fitting or selection.

Candidate seeds 20261125 through 20261129 were fixed before generating labels. Each pool contains 1,000 unique vectors. Actual bit strings were disjoint across all five pools, the original development set, and the original holdout. All five sets of scores and permutations were written before any new pool was labeled. Each used the original tie priority and random-order seeds 0–29. The 75 rotating method replays on this arm64 Mac checked 75,000 per-pattern detection sets against the complete ground truth outside the timers.

The ignored directory `data/processed/c432_five_pools/<seed>/` contains the frozen scores and permutations in `frozen.json` and full labels and replay cost curves in `evaluation.json`. The versioned summary records their SHA-256 hashes, every shuffle's two coverage outcomes and all three measured times to target for each timed method. Timings and timing-dependent hashes vary across executions. [Full results by pool and permutation](../results/c432_five_pools.json)
