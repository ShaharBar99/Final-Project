"""Phase B, Proposal 2 - random feature subsets (max_features=2) & permutation importance.

Validation checks from the advisor brief:
  * the new model differs ONLY in max_features=2 vs 1.0 (all other hyperparameters identical);
  * PageRank is never included as a predictor;
  * cached inference matches direct score_graph inference on perturbed graphs (<= 1e-12);
  * held-out permutation importance is deterministic with fixed seeds and reports mean + SD;
  * 9-method evaluation preserves existing methods, PageRank fidelity identity, and renders plots.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from src import (
    experiment,
    feature_subsets,
    feature_subsets_analysis as fsa,
    features,
    fidelity,
    fidelity_analysis as fa,
    mean_aggregation,
    model,
    perturb,
    scaling,
)
from tests.test_pipeline import synthetic_citations


@pytest.fixture(scope="module")
def synthetic_setup():
    g = synthetic_citations(180, seed=6)
    raw = features.compute_features(g)
    scaler = scaling.fit_scaler(raw)
    x = scaling.apply_scaler(scaler, raw)
    cols = feature_subsets.predictors()
    y = x[model.TARGET]

    forests = {name: model.train_model(x[c], y, seed=42)
               for name, c in experiment.VARIANTS.items()}
    subset_forest = feature_subsets.train_subset_model(x[cols], y, seed=42)
    base, _ = experiment.score_graph(g, scaler, forests)
    base = base.loc[list(g.nodes)]
    order = perturb.time_order(g)
    scores, _ = experiment.run_setting(g, "remove", 0.1, 3, scaler, forests, order, seed=13)
    return g, raw, scaler, x, forests, subset_forest, base, order, scores


def test_only_max_features_differs(synthetic_setup):
    _, _, _, _, forests, subset_forest, _, _, _ = synthetic_setup
    feature_subsets.verify_only_max_features_differs(forests["without_pagerank"], subset_forest)

    # Any extra hyperparameter change must be rejected
    bad = RandomForestRegressor(random_state=42, n_estimators=100, min_samples_leaf=5, max_features=2, n_jobs=-1)
    with pytest.raises(ValueError, match="differ only in 'max_features'"):
        feature_subsets.verify_only_max_features_differs(forests["without_pagerank"], bad)


def test_pagerank_rejected_as_predictor(synthetic_setup):
    _, _, _, x, _, _, _, _, _ = synthetic_setup
    assert model.TARGET not in feature_subsets.predictors()
    with pytest.raises(ValueError, match="PageRank"):
        feature_subsets.train_subset_model(x, x[model.TARGET], seed=42)


def test_cached_inference_matches_direct_score_graph(synthetic_setup):
    g, _, scaler, x, _, subset_forest, base, order, scores = synthetic_setup
    rebuilt = feature_subsets.predict_from_cached(subset_forest, scores, experiment.METHODS, scaler)
    for run in range(scores.shape[0]):
        damaged = perturb.perturb(g, "remove", 0.1, perturb.run_rng(13, "remove", 0.1, run), order)
        direct = feature_subsets.score_graph(damaged, scaler, subset_forest).loc[list(g.nodes)]
        assert np.allclose(rebuilt[run], direct.to_numpy(), rtol=0, atol=1e-12)

    base_rebuilt = feature_subsets.base_from_cached(subset_forest, base, scaler)
    base_direct = experiment.to_pagerank_units(model.predict_scores(subset_forest, x.loc[base.index]), scaler)
    assert np.allclose(base_rebuilt.to_numpy(), base_direct.to_numpy(), rtol=0, atol=1e-12)


def test_holdout_permutation_importance_is_deterministic(synthetic_setup):
    _, _, _, x, forests, subset_forest, _, _, _ = synthetic_setup
    cols = feature_subsets.predictors()
    m1, imp1 = feature_subsets.holdout_importance_comparison(
        x[cols], x[model.TARGET], forests["without_pagerank"], subset_forest, seed=42, n_repeats=10
    )
    m2, imp2 = feature_subsets.holdout_importance_comparison(
        x[cols], x[model.TARGET], forests["without_pagerank"], subset_forest, seed=42, n_repeats=10
    )
    pd.testing.assert_frame_equal(m1, m2)
    pd.testing.assert_frame_equal(imp1, imp2)
    assert set(m1["method"]) == {model.PRIMARY_MODEL, feature_subsets.METHOD}
    assert set(imp1["feature"]) == set(cols)
    assert (imp1["permutation_importance_std"] >= 0).all()


def test_9method_evaluation_and_plots(synthetic_setup, tmp_path):
    _, _, scaler, x, forests, subset_forest, base, _, scores = synthetic_setup
    per_run, cv, zero, ext_base, ext_methods = fsa.evaluate_setting_9methods(
        scores, experiment.METHODS, base, scaler, subset_forest, top_ks=(10,)
    )
    assert len(ext_methods) == len(experiment.METHODS) + 2
    assert ext_methods[-2:] == [mean_aggregation.METHOD, feature_subsets.METHOD]
    assert set(per_run["method"]) == set(ext_methods)

    per_run.insert(0, "level", 0.1)
    per_run.insert(0, "kind", "remove")
    baseline = fidelity.baseline_fidelity_and_resolution(ext_base)
    fa.verify_pagerank_identities(baseline, per_run.rename(columns={"spearman": "stability"}))

    summary = fsa.summarize(per_run, baseline)
    paired = fsa.paired_differences(per_run)
    assert ((paired["a"] == feature_subsets.METHOD) & (paired["b"] == model.PRIMARY_MODEL)).any()

    cols = feature_subsets.predictors()
    _, imp = feature_subsets.holdout_importance_comparison(
        x[cols], x[model.TARGET], forests["without_pagerank"], subset_forest, seed=42, n_repeats=5
    )
    p1 = tmp_path / "sf9.png"
    p2 = tmp_path / "imp.png"
    fsa.plot_stability_fidelity_9methods(summary, p1, dataset="synthetic", feature_set="full")
    fsa.plot_feature_importance(imp, p2, dataset="synthetic", feature_set="full")
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0
