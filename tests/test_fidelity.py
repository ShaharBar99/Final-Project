"""Phase B, Proposal 3 - Fidelity to original PageRank and ranking resolution.

Validation checks from the advisor brief:
  * PageRank fidelity equals PageRank self-stability for every repetition;
  * baseline PageRank fidelity is 1 when its ranking is non-constant;
  * constant rankings yield NaN (undefined), never 1.0 or 0.0;
  * resolution, tie fraction and largest tie fraction match hand calculations
    after 12-significant-digit rounding;
  * paired differences and summaries exclude NaN properly and preserve valid counts.
"""
import numpy as np
import pandas as pd
import pytest

from src import (
    experiment,
    features,
    fidelity,
    fidelity_analysis as fa,
    mean_aggregation,
    model,
    perturb,
    scaling,
)
from tests.test_pipeline import synthetic_citations


def test_resolution_stats_hand_calculation():
    # 10 nodes, 4 distinct scores: counts [4, 3, 2, 1]
    scores = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0]
    res = fidelity.resolution_stats(scores)
    assert res["unique_count"] == 4
    assert res["resolution"] == pytest.approx(0.4)
    assert res["tie_fraction"] == pytest.approx(0.9)       # 4 + 3 + 2 = 9 of 10
    assert res["largest_tie_fraction"] == pytest.approx(0.4)


def test_resolution_stats_all_distinct_and_all_constant():
    distinct = fidelity.resolution_stats([1.0, 2.0, 3.0, 4.0])
    assert distinct["unique_count"] == 4
    assert distinct["resolution"] == pytest.approx(1.0)
    assert distinct["tie_fraction"] == pytest.approx(0.0)
    assert distinct["largest_tie_fraction"] == pytest.approx(0.25)

    # floating-point noise in the 16th digit is collapsed by 12-sig-digit rounding
    const = fidelity.resolution_stats([0.5, 0.5 + 1e-16, 0.5 - 1e-16, 0.5])
    assert const["unique_count"] == 1
    assert const["resolution"] == pytest.approx(0.25)
    assert const["tie_fraction"] == pytest.approx(1.0)
    assert const["largest_tie_fraction"] == pytest.approx(1.0)


def test_constant_ranking_gives_nan_not_one():
    base = pd.DataFrame({
        "pagerank": [0.4, 0.3, 0.2, 0.1],
        "const": [1.0, 1.0, 1.0, 1.0],
        "reversed": [0.1, 0.2, 0.3, 0.4],
    })
    b = fidelity.baseline_fidelity_and_resolution(base).set_index("method")
    assert b.loc["pagerank", "baseline_fidelity"] == pytest.approx(1.0)
    assert np.isnan(b.loc["const", "baseline_fidelity"])
    assert b.loc["reversed", "baseline_fidelity"] == pytest.approx(-1.0)


def test_synthetic_pipeline_pagerank_identity_and_mean_inclusion(tmp_path):
    g = synthetic_citations(160, seed=4)
    raw = features.compute_features(g)
    scaler = scaling.fit_scaler(raw)
    x = scaling.apply_scaler(scaler, raw)
    forests = {name: model.train_model(x[cols], x[model.TARGET], seed=5)
               for name, cols in experiment.VARIANTS.items()}
    base, _ = experiment.score_graph(g, scaler, forests)
    base = base.loc[list(g.nodes)]
    order = perturb.time_order(g)
    scores, _ = experiment.run_setting(g, "remove", 0.1, 3, scaler, forests, order, seed=9)

    mean_runs = mean_aggregation.mean_from_cached(scores, experiment.METHODS, scaler)
    ext_scores, ext_methods = mean_aggregation.append_method(scores, experiment.METHODS, mean_runs)
    ext_base = base.copy()
    ext_base[mean_aggregation.METHOD] = mean_aggregation.base_from_cached(base, scaler).to_numpy()

    baseline = fidelity.baseline_fidelity_and_resolution(ext_base)
    per_run = fidelity.evaluate_setting_fidelity(ext_scores, ext_base, ext_methods)
    per_run.insert(0, "level", 0.1)
    per_run.insert(0, "kind", "remove")

    # Identity checks: baseline PageRank fidelity = 1, perturbed fidelity == stability
    fa.verify_pagerank_identities(baseline, per_run)
    assert set(per_run["method"]) == set(experiment.METHODS) | {mean_aggregation.METHOD}

    summary = fa.summarize(per_run, baseline)
    paired = fa.paired_differences(per_run)
    assert len(summary) == len(ext_methods)
    assert not paired.empty

    # Smoke-test scatter plot rendering
    plot_path = tmp_path / "stability_fidelity.png"
    fa.plot_stability_fidelity(summary, plot_path, dataset="synthetic", feature_set="full")
    assert plot_path.exists() and plot_path.stat().st_size > 0


def test_paired_fidelity_handles_nan():
    per_run = pd.DataFrame({
        "kind": "remove", "level": 0.1,
        "method": [model.PRIMARY_MODEL] * 3 + [mean_aggregation.METHOD] * 3 + ["pagerank"] * 3,
        "run": [0, 1, 2] * 3,
        "stability": [0.9, 0.8, 0.7, 0.8, 0.8, 0.8, 0.7, 0.7, 0.7],
        "fidelity": [0.95, np.nan, 0.85, 0.80, 0.75, 0.85, 0.7, 0.7, 0.7],
        "unique_count": 10, "resolution": 0.5, "tie_fraction": 0.5, "largest_tie_fraction": 0.2,
    })
    paired = fa.paired_differences(per_run)
    row = paired[(paired["a"] == model.PRIMARY_MODEL)
                 & (paired["b"] == mean_aggregation.METHOD)
                 & (paired["metric"] == "fidelity")].iloc[0]
    assert row["n"] == 2
    assert row["mean_diff"] == pytest.approx(0.075)
    assert (row["wins"], row["ties"], row["losses"]) == (1, 1, 0)
