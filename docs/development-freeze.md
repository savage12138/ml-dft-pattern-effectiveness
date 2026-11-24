# Development checks and the c1908 model freeze

Ridge and the shallow tree kept one feature, the fraction of primary-input bits set to one. The rare-fault logistic classifier kept all 35 features. Input-only ridge averaged 87.05% total coverage over the first 250 patterns, effectively tying the 30-shuffle random mean of 87.05%. Full-feature logistic regression averaged 39.95% rare coverage against 30.34% for random, with much of its advantage on c432. These are development comparisons across three circuit families. c1908 remains sealed.

## Input-only versus full features

Each entry averages the fraction of distinct faults covered after prefixes 1 through 250. Each circuit uses its own complete denominator. c432, c880 and the combined c499/c1355 family each receive one third of the weight. Within the combined family each circuit receives half the family's weight. Coverage across 30 random orders of each pool provides the random mean.

| Model | Coverage objective | Random | Input-only | All 35 features | Frozen fit |
| --- | --- | ---: | ---: | ---: | --- |
| Ridge | Total | 87.05% | **87.05%** | 77.37% | Input one-fraction, α = 100 |
| Shallow tree | Total | 87.05% | **86.48%** | 86.42% | Input one-fraction, depth 2, minimum 10 rows per leaf |
| Logistic | Rare | 30.34% | 21.42% | **39.95%** | Full schema, balanced class weights, C = 1 |

The tree's input-only advantage over its full-feature version was 0.064 percentage points. The full tree had *lower* mean absolute error for predicting an individual pattern's detection fraction (0.0366 versus 0.0594). Predicting individual effectiveness and choosing a sequence that covers distinct faults answer different questions.

At a fixed budget of 50 patterns, cells give **input-only / full-feature** counts of distinct faults. The regressors target all modeled faults. Logistic targets the empirically rare set.

| Held-out circuit | Ridge, total | Tree, total | Logistic, rare | Random mean, total / rare |
| --- | ---: | ---: | ---: | ---: |
| c432 | 748 / 586 | 767 / 705 | 2 / 27 | 742.9 / 6.3 |
| c880 | 1,516 / 1,496 | 1,410 / 1,544 | 1 / 5 | 1,498.3 / 9.4 |
| c499 | 789 / 607 | 839 / 779 | 24 / 0 | 775.5 / 11.6 |
| c1355 | 2,073 / 1,640 | 2,256 / 2,078 | 24 / 0 | 2,174.7 / 42.4 |

The inexpensive extractor uses just the candidate vectors. We checked every extracted value against the `input_one_fraction` column of the full schema. The full extractor additionally prepares circuit topology and runs healthy logic simulation. Median extraction time across three measurements ranged from 0.93 to 1.42 ms per pool for the input feature and from 123 to 368 ms for the full schema. The release records the individual measurements and offline label and fitting costs. Extraction time covers building the matrix for 1,000 candidates. End-to-end deployment will also include scoring, ordering and simulation. [Development measurements](../results/c1908_freeze_v1/development.json) · [Fitted model manifest](../results/c1908_freeze_v1/manifest.json)

## Within-circuit training-label shuffle

In each outer fold we shuffled the eligible training labels separately within each circuit, preserving its fraction distribution and number of rare-positive patterns. A pattern's total and rare labels moved together. All methods and both feature modes used the same ten seeded permutations. Each control refitted its transforms and estimator with the same settings as the corresponding true-label model. Evaluation features, labels, original row identities and tie priorities stayed fixed.

| Model and features | True-label coverage | Shuffled-label mean [range across ten seeds] | Prediction metric | True labels | Shuffled mean |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge, input | 87.05% | 84.82% [84.73–84.95] | Fraction MAE | 0.0578 | 0.0578 |
| Ridge, full | 77.37% | 75.45% [64.38–84.66] | Fraction MAE | 0.1166 | 0.0668 |
| Tree, input | 86.48% | 87.17% [86.34–88.08] | Fraction MAE | 0.0594 | 0.0604 |
| Tree, full | 86.42% | 85.20% [80.93–87.39] | Fraction MAE | 0.0366 | 0.0812 |
| Logistic, input | 21.42% | 26.72% [18.68–37.30] | Rare-hit AP | 0.0738 | 0.0719 |
| Logistic, full | 39.95% | 25.93% [7.17–51.55] | Rare-hit AP | 0.1963 | 0.1309 |

The input ridge exceeded every shuffled-label ridge on coverage, while still tying random ordering. The input tree's coverage fell inside its shuffle range. The full rare classifier beat its shuffled mean for both rare coverage and average precision (AP), but some shuffles achieved higher coverage. The family-weighted rare-positive prevalence was 6.52%. A shuffled-label model still learns circuit-level differences and can impose a structured ordering on unseen inputs. These ten controls measure sensitivity to training labels and supply no independent replications of unseen circuits.

## What was fitted and frozen

- The two existing 1,000-pattern partitions per development circuit were reconstructed and checked against historical input/label evidence. Inner hyperparameter selection and fitting for the checks used only eligible training partitions. Paired comparisons used the original, previously studied 1,000-pattern evaluation partitions. The full-feature arm reproduced the earlier studies' hyperparameters, regression metrics and rare-classifier results.
- The feature choice uses the larger true-label, family-weighted first-quarter coverage for each model's objective. Exact ties favor input-only. Final regressor settings were chosen by leave-one-family-out validation on the four original training pools using the existing grids and coverage-first selection rule. c499 and c1355 stayed together throughout validation. The fixed rare classifier uses the independently defined 1–20 observation target.
- Each selected pipeline was refitted on all 8,000 development rows, with original labels and training-only transforms. The release contains three fitted sklearn pipelines, the selected feature names in order, tie seed, dependency and file hashes, and unrounded per-circuit score fingerprints. All 24,000 scores matched after reloading the three models. The final transfer comparison uses ridge, tree, rare logistic, random and input diversity. Earlier count-target models and extensions such as the proposed SCOAP heuristic are outside this frozen comparison.

## Reserved final evaluation

The committed protocol fixes five independent uniform pools of 1,000 patterns at seeds **19081001–19081005**. The separate uniform 4,096-pattern rarity reference uses seed **19084096**. Its map belongs only to the evaluator. The model-freeze command reads only development circuits and does not generate these final vectors. [Final evaluation protocol](../configs/c1908_final_v1.json)

At final evaluation, validate the exact circuit and its fault universe against the independent simulator. Freeze all five pools' permutations before consulting the evaluator's labels or rarity map. Report total coverage through 250 patterns as the primary endpoint, fixed-budget total and rare coverage including at 50, prediction metrics, and measured runtime at matched budgets and coverage. Use the 30 random orders for coverage and pair timing with seed 0's own coverage. Compare each model with both random and input diversity on the same pool. The protocol also fixes rare sensitivity thresholds, reporting of unreachable targets, three rotating runtime measurements and the engineering-effect criterion. Five pools test ordering variability on one unseen circuit.

To reproduce the development comparison and refit without replacing the published bundle, run `.venv/bin/python scripts/freeze_development_models.py --output /tmp/dft-freeze-reproduction` with an unused output path. Load the versioned pipelines through `dft_effectiveness.frozen_ranking.load_frozen` or rank input patterns with `frozen_order` in the locked environment. The trusted local loader verifies the model checksum and feature order before scoring. Runtime measurements can vary. [Feature definitions](features.md) · [Original grouped regression comparison](diversity-fraction.md) · [Independent rare-fault experiment](rare-faults.md)
