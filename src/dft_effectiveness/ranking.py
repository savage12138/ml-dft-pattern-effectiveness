"""Training-only preprocessing and reproducible ranking for the c432 experiment."""

import random
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dft_effectiveness.coverage import cumulative_coverage
from dft_effectiveness.features import FEATURE_NAMES, FeatureExtractor


# Generate the same candidate distribution as the original labeling pilot.
def generate_patterns(input_count, count, seed):
    # Reject empty populations before any model fitting.
    if input_count <= 0 or count <= 0:
        # Explain the minimum valid candidate dimensions.
        raise ValueError("Input width and candidate count must be positive.")
    # Isolate this generator from all other random operations.
    generator = random.Random(seed)
    # Preserve every candidate, including repeated input vectors.
    return [tuple(generator.randrange(2) for _ in range(input_count)) for _ in range(count)]


# Keep copies of the same input vector together during development splitting.
def split_development(patterns, validation_fraction, seed):
    # Use actual input bits as group identities, never fault labels.
    groups = ["".join(map(str, pattern)) for pattern in patterns]
    # Reserve whole groups for validation.
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    # Return original row positions without deleting duplicates.
    return next(splitter.split(np.arange(len(patterns)), groups=groups))


# Check final-pool independence without silently removing overlapping candidates.
def require_disjoint(development, test):
    # Compare complete bit vectors across the two populations.
    if set(development).intersection(test):
        # Stop so an overlap cannot masquerade as an unseen test pattern.
        raise ValueError("Development and test input vectors overlap; no rows were removed.")


# Extract the numeric whitelist and measure all required healthy feature work.
def extract_matrix(circuit, patterns):
    # Start the reusable topology-preparation timer.
    start = perf_counter()
    # Compute structural signal groups without any labels.
    extractor = FeatureExtractor(circuit)
    # Record the one-time preparation separately.
    preparation = perf_counter() - start
    # Start timing healthy simulation and numeric matrix assembly.
    start = perf_counter()
    # Calculate every candidate independently.
    records = [extractor.extract(pattern) for pattern in patterns]
    # Select only schema-defined features, excluding IDs, labels, and runtimes.
    matrix = np.asarray([[row[name] for name in FEATURE_NAMES] for row in records], dtype=float)
    # Include both extraction and matrix assembly in the reported cost.
    extraction = perf_counter() - start
    # Reject undefined model inputs.
    if not np.isfinite(matrix).all():
        # Stop before fitting transforms on invalid data.
        raise ValueError("Features must be finite.")
    # Return the data and the two measured feature costs.
    return matrix, {"topology_seconds": preparation, "extraction_seconds": extraction}


# Construct an unfitted supervised pipeline with independent preprocessing state.
def make_model(method, parameters, seed):
    # Learn constant-column removal from fitting rows only.
    steps = [("constant", VarianceThreshold())]
    # Forests retain the original feature axes without scaling or PCA.
    if method == "random_forest":
        # Fix randomness and use one worker for comparable repeatable timings.
        estimator = RandomForestRegressor(random_state=seed, n_jobs=1, **parameters)
    # Ridge models use standardized numeric features.
    elif method in ("ridge", "pca_ridge"):
        # Fit means and scales inside the pipeline, never on held-out rows.
        steps.append(("scale", StandardScaler()))
        # Add compression only to the explicitly named PCA comparison.
        if method == "pca_ridge":
            # Derive component count from training explained variance.
            steps.append(("pca", PCA(n_components=parameters["variance"], svd_solver="full")))
        # Apply the predeclared regularization setting.
        estimator = Ridge(alpha=parameters["alpha"])
    # Reject unsupported methods rather than substituting an estimator.
    else:
        # Explain the invalid method name.
        raise ValueError(f"Unknown supervised method: {method}")
    # Place the predictor after all learned transforms.
    steps.append(("model", estimator))
    # Return the combined training and prediction interface.
    return Pipeline(steps)


# Learn a feature-reconstruction model without accepting target labels.
class SPEModel:
    """SPE measures healthy-feature novelty, not predicted fault count."""

    # Fix the explained-variance rule before examining evaluation labels.
    def __init__(self, variance=0.95):
        # Save the unsupervised setting for fitting and provenance.
        self.variance = variance

    # Fit the novelty model using only its reference feature population.
    def fit(self, features):
        # Learn which columns vary in the fitting population.
        self.constant_ = VarianceThreshold()
        # Learn reference feature means and scales.
        self.scale_ = StandardScaler()
        # Configure the fixed explained-variance retention rule.
        self.pca_ = PCA(n_components=self.variance, svd_solver="full")
        # Remove training-constant columns before scaling.
        active = self.constant_.fit_transform(features)
        # Express active features in standardized units.
        standardized = self.scale_.fit_transform(active)
        # Learn the subspace without passing fault labels.
        self.pca_.fit(standardized)
        # Support construction followed by fitting in one expression.
        return self

    # Calculate squared reconstruction residual for each new candidate.
    def score_samples(self, features):
        # Reuse the fitted column mask.
        active = self.constant_.transform(features)
        # Reuse the fitted means and scales without refitting.
        standardized = self.scale_.transform(active)
        # Project into the retained principal-component coordinates.
        coordinates = self.pca_.transform(standardized)
        # Reconstruct in the same standardized feature space.
        reconstructed = self.pca_.inverse_transform(coordinates)
        # Sum squared residuals across the active features.
        return np.sum((standardized - reconstructed) ** 2, axis=1)


# Rank every candidate with reproducible, label-independent handling of equal scores.
def ranked_order(scores, tie_seed):
    # Convert predictions to a plain floating-point array.
    scores = np.asarray(scores, dtype=float)
    # Require exactly one finite score per candidate.
    if scores.ndim != 1 or not np.isfinite(scores).all():
        # Reject ambiguous shapes, infinities, and missing scores.
        raise ValueError("Scores must be a finite one-dimensional array.")
    # Retain every candidate position.
    order = list(range(len(scores)))
    # Establish a common random priority for exact score ties.
    random.Random(tie_seed).shuffle(order)
    # Stable sorting preserves that priority when scores are equal.
    return sorted(order, key=lambda index: -scores[index])


# Evaluate ranking utility using distinct coverage at fixed budgets.
def coverage_objective(detections, order, budgets, fault_count):
    # Require a full permutation rather than a filtered candidate subset.
    if sorted(order) != list(range(len(detections))):
        # Reject missing, duplicated, or invalid indices.
        raise ValueError("Ranking must contain every candidate exactly once.")
    # Validate the full-fault denominator and reporting budgets.
    if fault_count <= 0 or not budgets or any(b <= 0 or b > len(order) for b in budgets):
        # Prevent undefined or out-of-range coverage calculations.
        raise ValueError("Invalid coverage budgets or fault count.")
    # Accumulate complete fault sets through the proposed ordering.
    curve = cumulative_coverage(detections, order)
    # Weight the predeclared validation budgets equally.
    return float(np.mean([curve[budget] / fault_count for budget in budgets]))


# Select supervised settings without accepting final test data.
def select_parameters(method, grid, train_x, train_y, validation_x, validation_detections,
                      # Keep validation budgets, denominator, and random seeds explicit.
                      budgets, fault_count, model_seed, tie_seed):
    # Derive secondary count targets from complete validation detection sets.
    validation_y = np.asarray([len(faults) for faults in validation_detections], dtype=float)
    # Preserve every configuration's validation evidence.
    trials = []
    # Visit configurations in declared order for deterministic final tie breaking.
    for parameters in grid:
        # Construct fresh transforms and a fresh estimator.
        model = make_model(method, parameters, model_seed)
        # Start the offline fit timer.
        start = perf_counter()
        # Fit every learned parameter on training rows only.
        model.fit(train_x, train_y)
        # Record fitting cost without using runtime to select a winner.
        fit_seconds = perf_counter() - start
        # Predict validation rows without fitting on them.
        predictions = model.predict(validation_x)
        # Rank the entire validation pool.
        order = ranked_order(predictions, tie_seed)
        # Measure the predeclared distinct-coverage objective.
        coverage = coverage_objective(validation_detections, order, budgets, fault_count)
        # Keep prediction RMSE as a secondary diagnostic and tie breaker.
        rmse = float(np.sqrt(mean_squared_error(validation_y, predictions)))
        # Save this trial's setting, quality, and offline cost.
        trials.append({"parameters": dict(parameters), "coverage_score": coverage,
                       # Preserve error and timing separately from coverage.
                       "count_rmse": rmse, "fit_seconds": fit_seconds})
    # Prefer coverage, then lower RMSE, then earlier declared settings.
    best = max(range(len(trials)), key=lambda i: (trials[i]["coverage_score"], -trials[i]["count_rmse"], -i))
    # Return only chosen settings and the complete selection log.
    return dict(trials[best]["parameters"]), trials
