"""Phase B, Proposal 1 - non-learned mean aggregation.

Validation checks from the advisor brief:
  * the mean uses exactly the primary-model predictors and never PageRank;
  * it uses the frozen scaler without clipping or refitting;
  * rebuilding it from cached natural-unit arrays matches a direct calculation
    on a small fixture (same graphs, same seeds, same node order);
  * existing methods and their stored scores are not changed.
"""
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src import experiment, features, mean_aggregation, mean_aggregation_analysis as maa
from src import model, perturb, scaling, stability
from tests.test_pipeline import synthetic_citations


def test_predictors_are_primary_model_inputs_without_pagerank():
    cols = mean_aggregation.predictors()
    assert cols == model.MODEL_ROLES[model.PRIMARY_MODEL]["features"]
    assert model.TARGET not in cols
    assert len(cols) == len(features.FEATURE_NAMES) - 1


def test_mean_matches_hand_calculation_and_ignores_pagerank():
    raw = pd.DataFrame({c: [0.0, 5.0, 10.0] for c in features.FEATURE_NAMES}, index=["a", "b", "c"])
    raw["pagerank"] = [100.0, -3.0, 7.0]  # would change the mean if it were used
    scaler = scaling.fit_scaler(raw)
    score = mean_aggregation.mean_from_raw(raw, scaler)
    assert score.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert score.name == mean_aggregation.METHOD


def test_frozen_scaler_is_not_clipped_or_refitted():
    raw = pd.DataFrame({c: [0.0, 10.0] for c in features.FEATURE_NAMES})
    scaler = scaling.fit_scaler(raw)
    perturbed = pd.DataFrame({c: [-10.0, 20.0] for c in features.FEATURE_NAMES})
    score = mean_aggregation.mean_from_raw(perturbed, scaler)
    assert score.tolist() == pytest.approx([-1.0, 2.0])  # outside [0, 1] on purpose


def test_zero_range_column_follows_sklearn_convention():
    raw = pd.DataFrame({c: [0.0, 10.0] for c in features.FEATURE_NAMES})
    raw["kcore"] = [3.0, 3.0]  # constant on the original graph -> scale 1, shift 3
    scaler = scaling.fit_scaler(raw)
    cols = mean_aggregation.predictors()
    score = mean_aggregation.mean_from_raw(pd.DataFrame({**{c: [10.0] for c in features.FEATURE_NAMES},
                                                         "kcore": [5.0]}), scaler)
    expected = ((len(cols) - 1) * 1.0 + (5.0 - 3.0)) / len(cols)
    assert score.iloc[0] == pytest.approx(expected)


def test_missing_scaler_column_is_an_error():
    raw = pd.DataFrame({c: [0.0, 1.0] for c in features.FEATURE_NAMES})
    scaler = scaling.fit_scaler(raw)
    with pytest.raises(KeyError):
        mean_aggregation.mean_from_raw(raw.drop(columns="pagerank"), scaler)


@pytest.fixture(scope="module")
def fixture_runs():
    """Small synthetic experiment that mirrors run_all: cached array + base scores."""
    g = synthetic_citations(200, seed=3)
    raw = features.compute_features(g)
    scaler = scaling.fit_scaler(raw)
    x = scaling.apply_scaler(scaler, raw)
    forests = {name: model.train_model(x[cols], x[model.TARGET], seed=5)
               for name, cols in experiment.VARIANTS.items()}
    base, _ = experiment.score_graph(g, scaler, forests)
    base = base.loc[list(g.nodes)]
    order = perturb.time_order(g)
    scores, _ = experiment.run_setting(g, "remove", 0.1, 3, scaler, forests, order, seed=11)
    return g, scaler, forests, base, order, scores, x


def test_cached_reconstruction_matches_direct_calculation(fixture_runs):
    g, scaler, _, base, order, scores, x = fixture_runs
    rebuilt = mean_aggregation.mean_from_cached(scores, experiment.METHODS, scaler)
    for run in range(scores.shape[0]):
        damaged = perturb.perturb(g, "remove", 0.1, perturb.run_rng(11, "remove", 0.1, run), order)
        direct = mean_aggregation.score_graph(damaged, scaler).loc[list(g.nodes)]
        assert np.allclose(rebuilt[run], direct.to_numpy(), rtol=0, atol=1e-12)
    base_mean = mean_aggregation.base_from_cached(base, scaler)
    direct_base = x.loc[base.index, mean_aggregation.predictors()].mean(axis=1)
    assert np.allclose(base_mean.to_numpy(), direct_base.to_numpy(), rtol=0, atol=1e-12)


def test_appending_does_not_change_existing_methods(fixture_runs):
    _, scaler, _, base, _, scores, _ = fixture_runs
    before = scores.copy()
    mean_runs = mean_aggregation.mean_from_cached(scores, experiment.METHODS, scaler)
    ext, methods = mean_aggregation.append_method(scores, experiment.METHODS, mean_runs)
    assert np.array_equal(scores, before)
    assert methods[:-1] == experiment.METHODS and methods[-1] == mean_aggregation.METHOD
    assert np.array_equal(ext[:, :, :-1], scores)


def test_existing_metrics_unchanged_when_mean_is_appended(fixture_runs):
    _, scaler, _, base, _, scores, _ = fixture_runs
    original, _ = stability.evaluate_setting(scores, base, experiment.METHODS, top_ks=(100, 1000))
    per_run, cv, zero, _, ext_base = maa.evaluate_setting_with_mean(scores, experiment.METHODS, base, scaler)
    assert "top10pct_kept" in per_run.columns
    assert set(per_run["method"]) == set(experiment.METHODS) | {mean_aggregation.METHOD}
    old = per_run[per_run["method"] != mean_aggregation.METHOD].reset_index(drop=True)
    cols = ["method", "run", "spearman", "kendall", "spearman_top10pct", "top100_kept", "top1000_kept"]
    pd.testing.assert_frame_equal(old[cols], original[cols])
    assert list(cv.columns)[-1] == mean_aggregation.METHOD


def test_top10pct_retention_matches_direct_definition(fixture_runs):
    _, scaler, _, base, _, scores, _ = fixture_runs
    per_run, *_ , ext_base = maa.evaluate_setting_with_mean(scores, experiment.METHODS, base, scaler)
    from src import ranking
    m = mean_aggregation.METHOD
    mean_runs = mean_aggregation.mean_from_cached(scores, experiment.METHODS, scaler)
    base_ranks = ranking.to_ranking(ext_base[m]).to_numpy()
    for run in range(scores.shape[0]):
        run_ranks = ranking.to_ranking(pd.Series(mean_runs[run])).to_numpy()
        expected = stability.top_k_retention(base_ranks, run_ranks, 0.1 * len(base_ranks))
        got = per_run[(per_run["method"] == m) & (per_run["run"] == run)]["top10pct_kept"].item()
        assert got == pytest.approx(expected)


def test_summary_and_paired_differences():
    per_run = pd.DataFrame({
        "kind": "remove", "level": 0.1,
        "method": [model.PRIMARY_MODEL] * 3 + [mean_aggregation.METHOD] * 3,
        "run": [0, 1, 2] * 2,
        "spearman": [0.9, 0.8, np.nan, 0.85, 0.8, 0.7],
        "kendall": [0.7, 0.6, 0.5, 0.6, 0.6, 0.6],
        "spearman_top10pct": 0.5, "top10pct_kept": 0.5, "top100_kept": 0.5, "top1000_kept": 0.5,
    })
    summary = maa.summarize(per_run)
    rf = summary[summary["method"] == model.PRIMARY_MODEL].iloc[0]
    assert rf["spearman_n"] == 2 and rf["spearman_mean"] == pytest.approx(0.85)
    assert rf["spearman_std"] == pytest.approx(0.05)  # population SD of (0.9, 0.8)
    paired = maa.paired_differences(per_run)
    row = paired[(paired["metric"] == "spearman") & (paired["a"] == model.PRIMARY_MODEL)].iloc[0]
    assert row["n"] == 2 and row["mean_diff"] == pytest.approx(0.025)
    assert (row["wins"], row["ties"], row["losses"]) == (1, 1, 0)
    k = paired[(paired["metric"] == "kendall") & (paired["a"] == model.PRIMARY_MODEL)].iloc[0]
    assert (k["wins"], k["ties"], k["losses"]) == (1, 1, 1)
