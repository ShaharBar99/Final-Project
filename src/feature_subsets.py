"""Proposal 2 (Phase B extension) - random feature subsets (max_features=2) & permutation importance.

Advisor question: does the feature-randomness mechanism hypothesized in Phase A (H2)
actually improve robustness?

The existing primary model (rf_without_pagerank) uses sklearn's default
max_features=1.0, so every predictor is eligible at every split and a dominant
feature (closeness) can be chosen repeatedly. Here we train an additional primary
model with max_features=2 while keeping every other hyperparameter identical
(n_estimators=200, min_samples_leaf=5, bootstrap=True, random_state=42).

Feature-subset rule (predefined before execution, never tuned on perturbation results):
  * full          : 2 of 4 predictors (degree, betweenness, closeness, kcore)
  * no_closeness  : 2 of 3 predictors (degree, betweenness, kcore) — tracked as a
                    separately identified reduced-feature configuration.

As with Proposal 1, this module does not modify experiment.METHODS or existing
caches. Perturbed predictions are computed from the cached natural-unit centrality
arrays using the verified frozen scaler and single-threaded deterministic inference,
converted back to PageRank units identically to experiment.score_graph.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from . import cache_metadata, config, experiment, features, model, scaling

METHOD = "rf_without_pagerank_mf2"
VERSION = 1
MAX_FEATURES = 2
HOLDOUT_TEST_SIZE = 0.2
PERMUTATION_REPEATS = 30
PERMUTATION_SCORING = "r2"


def predictors():
    """Predictor set for the restricted-feature primary model (never PageRank)."""
    cols = list(model.MODEL_ROLES[model.PRIMARY_MODEL]["features"])
    assert model.TARGET not in cols, "PageRank must not be an input to the primary model"
    return cols


def forest_settings(max_features=MAX_FEATURES):
    """Exact copy of model.FOREST_SETTINGS with max_features explicitly set."""
    return {**model.FOREST_SETTINGS, "max_features": max_features}


def verify_only_max_features_differs(baseline_forest, subset_forest, expected_max_features=MAX_FEATURES):
    """Validation check: the new model differs ONLY in max_features."""
    base_params = baseline_forest.get_params(deep=False)
    sub_params = subset_forest.get_params(deep=False)
    diff_keys = {k for k in set(base_params) | set(sub_params) if base_params.get(k) != sub_params.get(k)}
    if diff_keys != {"max_features"}:
        raise ValueError(
            f"expected models to differ only in 'max_features', but differed in {sorted(diff_keys)}: "
            f"baseline={ {k: base_params.get(k) for k in diff_keys} }, "
            f"subset={ {k: sub_params.get(k) for k in diff_keys} }"
        )
    if base_params["max_features"] != 1.0 or sub_params["max_features"] != expected_max_features:
        raise ValueError(
            f"expected max_features 1.0 vs {expected_max_features}, "
            f"got {base_params['max_features']} vs {sub_params['max_features']}"
        )


def _subset_model_spec(name, x, y, seed, max_features, scaler=None):
    estimator = RandomForestRegressor(random_state=seed, **forest_settings(max_features))
    return {
        "artifact_type": "random_forest_feature_subset",
        "extension_version": VERSION,
        "name": name,
        "dataset_fingerprint": cache_metadata.stable_fingerprint({
            "features": cache_metadata.table_fingerprint(x),
            "target": cache_metadata.table_fingerprint(y),
        }),
        "features": {
            "names": list(x.columns),
            "definitions": {c: features.FEATURE_DEFINITIONS[c] for c in x.columns},
            "target": model.TARGET,
        },
        "model": {
            "class": f"{type(estimator).__module__}.{type(estimator).__name__}",
            "hyperparameters": estimator.get_params(deep=False),
        },
        "training_seed": seed,
        "dependencies": cache_metadata.dependency_versions(),
        "scaler": cache_metadata.scaler_spec(scaler),
    }


def train_subset_model(x, y, seed=config.SEED, max_features=MAX_FEATURES,
                       cache_name=METHOD, scaler=None):
    """Fit the restricted-feature primary forest on the original graph."""
    if model.TARGET in x.columns:
        raise ValueError("PageRank must not be included in primary-model predictors")
    forest = RandomForestRegressor(random_state=seed, **forest_settings(max_features))
    forest.fit(x, y)
    forest._reproducibility_fingerprint = cache_metadata.stable_fingerprint(
        _subset_model_spec(cache_name, x, y, seed, max_features, scaler))
    return forest


def load_or_train_subset_model(x, y, models_dir, seed=config.SEED, max_features=MAX_FEATURES,
                               scaler=None, rebuild_invalid=False):
    """Load a validated restricted-feature forest, or train and cache it."""
    import joblib

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{METHOD}.joblib"
    spec = _subset_model_spec(METHOD, x, y, seed, max_features, scaler)
    if path.exists():
        try:
            payload = cache_metadata.validate_metadata(path, spec)
            forest = joblib.load(path)
            forest._reproducibility_fingerprint = payload["spec_fingerprint"]
            return forest
        except (cache_metadata.CacheValidationError, OSError, ValueError) as error:
            if not rebuild_invalid:
                raise cache_metadata.CacheValidationError(
                    f"subset model cache {path} is invalid; rerun with rebuild_invalid=True to replace it"
                ) from error
    forest = train_subset_model(x, y, seed=seed, max_features=max_features, scaler=scaler)
    joblib.dump(forest, path)
    cache_metadata.write_metadata(path, spec)
    return forest


def predict_from_raw(forest, raw, scaler):
    """Score a natural-unit centrality table in PageRank units (same path as experiment.score_graph)."""
    layout = list(scaler.feature_names_in_)
    missing = [c for c in layout if c not in raw.columns]
    if missing:
        raise KeyError(f"raw table lacks scaler columns {missing}")
    scaled = scaling.apply_scaler(scaler, raw[layout])
    pred_scaled = model.predict_scores(forest, scaled)
    return experiment.to_pagerank_units(pred_scaled, scaler).rename(METHOD)


def score_graph(g, scaler, forest):
    """Direct path: compute centralities of graph g and return natural-unit predictions."""
    return predict_from_raw(forest, features.compute_features(g), scaler)


def predict_from_cached(forest, scores, methods, scaler):
    """Score every repetition of a cached setting array (K x papers x methods) in PageRank units."""
    layout = list(scaler.feature_names_in_)
    missing = [c for c in layout if c not in methods]
    if missing:
        raise KeyError(f"cached array lacks raw centrality columns {missing}")
    idx = [list(methods).index(c) for c in layout]
    out = np.empty(scores.shape[:2], dtype=np.float64)
    for run in range(scores.shape[0]):
        raw = pd.DataFrame(scores[run][:, idx], columns=layout)
        out[run] = predict_from_raw(forest, raw, scaler).to_numpy()
    return out


def base_from_cached(forest, base_scores, scaler):
    """Original-graph predictions in PageRank units from runs/base_scores.csv."""
    return predict_from_raw(forest, base_scores, scaler)


def holdout_importance_comparison(x, y, full_baseline_forest, full_subset_forest,
                                  seed=config.SEED, max_features=MAX_FEATURES,
                                  n_repeats=PERMUTATION_REPEATS, test_size=HOLDOUT_TEST_SIZE):
    """Compare max_features=1.0 vs max_features=2 on the same 80/20 held-out split.

    Computes:
      * held-out R^2 and Spearman for both models
      * held-out permutation importance (scoring=r2, n_repeats=30, fixed seed, single-threaded)
      * impurity-based feature importances from the full-graph frozen models

    Note: correlated predictors (e.g. degree, closeness) can mask each other's
    permutation importance because shuffling one leaves the other informative.
    """
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=seed)
    ho_base = model.train_model(x_train, y_train, seed=seed)
    ho_sub = train_subset_model(x_train, y_train, seed=seed, max_features=max_features)
    verify_only_max_features_differs(ho_base, ho_sub, expected_max_features=max_features)

    metrics_rows = []
    imp_rows = []
    models_info = [
        (model.PRIMARY_MODEL, 1.0, ho_base, full_baseline_forest),
        (METHOD, max_features, ho_sub, full_subset_forest),
    ]
    for label, mf, ho_forest, full_forest in models_info:
        pred = model.predict_scores(ho_forest, x_test)
        metrics_rows.append({
            "method": label,
            "max_features": mf,
            "holdout_r2": float(r2_score(y_test, pred)),
            "holdout_spearman": float(pred.corr(y_test, method="spearman")),
            "train_nodes": int(len(x_train)),
            "test_nodes": int(len(x_test)),
            "n_repeats": int(n_repeats),
            "scoring": PERMUTATION_SCORING,
            "seed": int(seed),
        })
        # Single-threaded scoring for determinism
        saved_jobs = ho_forest.n_jobs
        ho_forest.n_jobs = 1
        try:
            perm = permutation_importance(
                ho_forest, x_test, y_test,
                scoring=PERMUTATION_SCORING,
                n_repeats=n_repeats,
                random_state=seed,
                n_jobs=1,
            )
        finally:
            ho_forest.n_jobs = saved_jobs

        full_imp = dict(zip(full_forest.feature_names_in_, full_forest.feature_importances_))
        ho_imp = dict(zip(ho_forest.feature_names_in_, ho_forest.feature_importances_))
        for i, feat in enumerate(x.columns):
            imp_rows.append({
                "method": label,
                "max_features": mf,
                "feature": feat,
                "impurity_importance_full": float(full_imp[feat]),
                "impurity_importance_holdout": float(ho_imp[feat]),
                "permutation_importance_mean": float(perm.importances_mean[i]),
                "permutation_importance_std": float(perm.importances_std[i]),
                "n_repeats": int(n_repeats),
                "scoring": PERMUTATION_SCORING,
            })

    return pd.DataFrame(metrics_rows), pd.DataFrame(imp_rows)
