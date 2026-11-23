# Local continuation: first c432 ML ranking experiment

Prepared 2026-11-23 after the managed cloud executor failed to start.
The user wants to continue in a new local Codex chat.

## Repository and exact state

- Repository: https://github.com/savage12138/ml-dft-pattern-effectiveness
- Local checkout: /Users/yidawang/Documents/ECE8803/ml-dft-pattern-effectiveness
- Continue branch: codex/c432-ranking-20261123
- Completed feature-extraction milestone on main: 654970dae7ea42c13c08738c97d3f9c08029ab18.
- This branch contains the verification workflow from 1debdbffa6ed3fc745e2c7103eafc3119aab7b35,
  the draft src/dft_effectiveness/ranking.py helpers, and configs/c432_ranking_v1.json.
- The new ML experiment has NOT been executed. No fitted models, held-out results,
  notebook 04, experiment driver, or ranking-specific tests have been completed.
  Review the helpers as draft implementation, not verified experimental evidence.
- GitHub Actions successfully ran the existing tests, lint, and original BENCH
  checksum checks at 1debdbf:
  https://github.com/savage12138/ml-dft-pattern-effectiveness/actions/runs/45287963150
  Those checks verify the earlier implementation, not the new ranking behavior.
- The failed cloud shell never became usable. GitHub connector operations were
  used to preserve this branch. The user's Mac checkout has NOT been inspected
  or synchronized by this cloud session.
- No pull request has been created. Main has not been updated with these drafts.

Read AGENTS.md, README.md, data/README.md, docs/features.md, and docs/fault-model.md.
Inspect local branch/status first, preserve any uncommitted work, fetch origin,
and safely continue the remote experiment branch (an isolated worktree is fine).
Do not force-push, overwrite local changes, or assume local main is current.
The user authorizes routine verified commits/pushes and safe local synchronization.

## User-approved experiment

Compare these five orderings on the same final c432 candidate pool:

1. Random ordering.
2. Ridge regression on the original numeric feature schema.
3. RandomForestRegressor on original feature axes, without PCA.
4. Training-only standardization and PCA followed by ridge.
5. Descending SPE (squared PCA reconstruction residual), an unsupervised novelty baseline.

Random forest follows the user's Module 3 wafer-map work, but the target is numeric
fault count rather than a defect category. Do not transfer class_weight or assume
the homework's selected ten-tree model will be best.
PCA/SPE follow Module 2. SPE describes unusual HEALTHY circuit features; it is not
a physical-fault detector, predicted fault count, or proof of rare-fault detection.
Gradient boosting is optional future work, not required for this milestone.

References:
- https://github.com/savage12138/wafer-map-classification
- https://github.com/aikhan123/khan-lab-website/blob/main/AI4Semi/notebooks/Module%202%20FDC/ECE8803-AI4_Lecture-2_MSPC.ipynb
- https://github.com/aikhan123/khan-lab-website/blob/main/AI4Semi/notebooks/Module%207%20Virtual%20Metrology/virtual-metrology.ipynb

## Fixed protocol (already written in configs/c432_ranking_v1.json)

- Recreate all 1,000 original development candidates with Python
  random.Random(20261109).randrange(2) in primary-input declaration order.
- Keep every candidate and full detection set, including duplicates/zero detections.
- Split development 75%/25% by complete input-vector groups, seed 20261123.
  Duplicates must not cross training/validation. The original pool is all unique.
- Fit each transform/model only on the training partition during selection.
  Use the explicit 35-column FEATURE_NAMES whitelist; IDs/raw bits/labels/timing
  are metadata, not features. The existing c432 pool has 13 varying columns.
- Supervised target: complete per-pattern detected-fault count.
- Select settings by mean DISTINCT full-universe coverage at validation budgets
  10, 25, 50, 100. Tie-break by lower validation count RMSE, then declared grid order.
- Ridge alpha: 0.1, 1, 10, 100.
- Forest: n_estimators 50/100, max_depth 4/8, min_samples_leaf 2/10;
  random_state 20261123, n_jobs=1 for reproducible timing.
- PCA+ridge: retained variance 0.90/0.95/0.99 crossed with the ridge alpha grid.
- SPE: fixed 0.95 retained variance. Fit without labels; no label-based tuning
  or anomaly threshold. Scores are summed squared standardized residuals.
- Fit fresh selected models on all development data AFTER selection.
- Only then generate 1,000 final-test patterns with independent seed 20261124.
  Assert actual bit-vector disjointness from development. Do not silently delete
  overlaps; fail with a clear message if an overlap is found.
- Produce scores and freeze test orderings before generating/reading test labels.
- Exact score ties use a common seeded random priority: validation 2026112301,
  final test 2026112401. Preserve all candidates.
- Coverage denominator is the complete 864-fault c432 stem-and-branch universe,
  including faults undetected by the pool. No fault dropping or collapsing.
- Report final coverage at 1, 10, 25, 50, 100, 250, 500, 1000 patterns.
  Random coverage uses seeds 0..29 (mean/min/max, not a confidence interval).
- No hyperparameter or protocol changes based on final test results.
- No cross-circuit generalization or empirical rare-fault claims at this stage.
  Keep c499/c1355 grouped in future validation; reserve c1908 for final evaluation.

## Existing evidence to reuse

- Healthy and deductive simulators already implemented and independently checked.
- Source hashes in saved independent reports must match current source_hashes(root)
  from scripts/validate_faults.py. Verify c17, c432, and the all-gates fixture.
- Original BENCH bytes/checksums must not change.
- The pilot's labels_sha256_excluding_timing in results/c432_pilot_summary.json
  identifies ordered records containing pattern_id, inputs, sorted detected_faults,
  and detection_count. Regenerate these records and assert the fingerprint matches
  before training. Do not modify the existing pilot or feature artifacts.
- Existing pilot detects 853/864 faults. At 50 patterns, informed count sorting
  covers 662 versus random mean 742.57, so good count prediction alone does not
  establish useful unique coverage. Final results may show no model benefit.

## Complete the implementation locally

The draft ranking.py includes candidate generation, group splitting, overlap
checks, numeric feature extraction, ridge/forest/PCA pipelines, SPE fitting/scoring,
stable score ordering, and validation-coverage selection. Review and test these.

Still required:
- scripts/run_ranking_experiment.py coordinating validated source checks,
  development labels/features, selection, fresh refits, final pool evaluation,
  timing, reproducible ignored bulk records, compact summaries, and figures.
- Meaningful ranking tests: training-only scaling/PCA; duplicated vectors kept
  together; full candidate retention/ties; coverage counts using independent
  set examples; SPE on a simple line versus an orthogonal point; invalid rankings;
  model selection restricted to development data; source/provenance consistency.
- Line-comment audit for source/scripts/tests/notebook cells.
- notebooks/04_ml_ranking_experiment.ipynb with executed beginner explanations,
  a simple SPE hand check, selected settings, fitted PCA dimensions, held-out
  regression diagnostics, distinct coverage, and runtime accounting.
- docs/ranking-experiment.md and status updates to README/data README/AGENTS.
  Clearly separate this completed experiment from later multi-circuit work.

Suggested artifacts:
- data/processed/c432_ranking_v1/development.jsonl, test.jsonl, evaluation.json
  (ignored bulk records, full permutations/coverage/timing curves; preserve all rows).
- results/c432_ranking_summary.json (versioned settings, hashes, selected
  configurations, validation trials, test metrics, timing scopes and limitations).
- results/c432_ranking_coverage.png and c432_ranking_runtime.png.
- A reproducible CLI command and the executed notebook.

## Runtime accounting

Report one-time development labeling, feature preparation, tuning, and final
fitting separately from costs incurred on each new candidate pool.

For each learned method, charge topology preparation, healthy feature extraction
and matrix assembly for ALL 1,000 candidates, inference/SPE scoring, ordering, and
deductive simulation of the selected prefix. Random needs no feature computation.
Do three complete ordered timing replays, rotating method execution order.
Verify every replay's full detection sets against ground truth outside timers.
Random timings use seed 0, paired with that exact ordering's coverage, rather
than incorrectly pairing seed-zero times with the thirty-order average curve.

Use clear terminology such as "component-accounted online time": sum measured
phases, excluding equality checks, coverage bookkeeping, file I/O, and evaluation-
only full-test labeling. Report common parsing/universe preparation separately.
Report costs/number of patterns to 90%, 95%, and 98% of ALL 864 faults; use null
when a target is unattained. Do not claim end-to-end ML savings unless supported.
Retain raw repetition values; three timing repeats are not a confidence interval.

## Verification and publication

Use Python 3.12 and .venv; inspect/reuse the local environment if present.
Run the appropriate new tests plus the complete existing suite and Ruff.
Execute notebook 04 and verify saved outputs and source/dataset hashes.
Keep simulation code unchanged unless a real issue requires it; changes there
require rerunning the existing independent fault-validation pipeline.

The current GitHub workflow is a preflight only. It installs the locked environment,
runs pytest/Ruff, and verifies raw checksums on this experiment branch. It does not
yet run the new experiment. Local execution can now perform that work directly.

Follow the user's comment-above-every-non-import-code-line preference, including
continuations/closing delimiters; preserve docstrings and multiline data literals.
For circuit equations use dot for AND, plus for OR, and overbar for inversion.

Commit/push completed verified changes, integrate safely into main once ready,
and verify both GitHub and the local checkout separately. If a PR is created,
attach it to the Codex task. Report actual measured outcomes even if ML/PCA/SPE
do not outperform random ordering.
