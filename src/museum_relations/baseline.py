"""Discovery-only grouped fitting of the metadata and visual baselines."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def fit_preprocessing(training):
    missing = np.isnan(training)
    medians = np.array([np.median(values[np.isfinite(values)]) if np.isfinite(values).any() else 0.0
                        for values in training.T])
    raw = np.column_stack((np.where(missing, medians, training), missing))
    standard = StandardScaler().fit(raw)
    terms = PolynomialFeatures(degree=2, include_bias=False).fit(standard.transform(raw))
    return medians, standard, terms


def transform(matrix, preprocessing):
    medians, standard, terms = preprocessing
    missing = np.isnan(matrix)
    return terms.transform(standard.transform(np.column_stack((np.where(missing, medians, matrix), missing))))


def feature_bounds(training):
    bounds = []
    for column in training.T:
        finite = column[np.isfinite(column)]
        bounds.append((finite.min(), finite.max()) if len(finite) else (0.,0.))
    return np.asarray(bounds, dtype=float)


def restrict_features(matrix, bounds):
    return np.clip(matrix, bounds[:,0], bounds[:,1])


def predict_baseline(fit, features):
    bounds = fit["support_bounds"]
    if bounds is not None:
        features = restrict_features(features, bounds)
    return fit["regression"].predict(transform(features, fit["preprocessing"]))


def fit_baseline(features, similarity, exhibitions, weights, *, role, alphas=(.1, 1, 10, 100),
                 constrain_to_training_support=False):
    if role != "discovery":
        raise ValueError("Fitting the baseline requires the discovery scope")
    features, similarity, exhibitions, weights = map(np.asarray, (features, similarity, exhibitions, weights))
    if (features.ndim != 2 or np.isinf(features).any() or not np.isfinite(similarity).all()
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Invalid discovery-pair inputs")
    groups = np.unique(exhibitions)
    if len(groups) < 2:
        raise ValueError("At least two discovery exhibitions are required for held-out validation")
    splitter = GroupKFold(4) if len(groups) >= 4 else LeaveOneGroupOut()
    predictions = {alpha: np.full(len(features), np.nan) for alpha in alphas}
    for train, test in splitter.split(features, similarity, groups=exhibitions):
        preprocessing = fit_preprocessing(features[train])
        testing = features[test]
        if constrain_to_training_support:
            testing = restrict_features(testing, feature_bounds(features[train]))
        train_design = transform(features[train], preprocessing)
        test_design = transform(testing, preprocessing)
        for alpha in alphas:
            regression = Ridge(alpha=alpha).fit(train_design, similarity[train], sample_weight=weights[train])
            predictions[alpha][test] = regression.predict(test_design)
    scores = {alpha: float(np.mean([np.average(
        (similarity[exhibitions == group] - predicted[exhibitions == group])**2,
        weights=weights[exhibitions == group]) for group in groups]))
        for alpha, predicted in predictions.items()}
    alpha = min(alphas, key=lambda value: (scores[value], value))
    preprocessing = fit_preprocessing(features)
    regression = Ridge(alpha=alpha).fit(transform(features, preprocessing), similarity, sample_weight=weights)
    residuals = similarity - predictions[alpha]
    residual_mean = np.average(residuals, weights=weights)
    return {"alpha": alpha, "cv_scores": scores, "preprocessing": preprocessing,
            "regression": regression, "oof_residual_sd": float(np.sqrt(
                np.average((residuals - residual_mean)**2, weights=weights))),
            "cv": type(splitter).__name__,
            "support_bounds": feature_bounds(features) if constrain_to_training_support else None}
