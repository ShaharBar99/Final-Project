"""Proposal 1 (Phase B extension) - non-learned mean aggregation of centralities.

Advisor question: does combining measures help by itself, or does the learned
Random Forest add something on top of a plain combination?

For every node v of a graph (original or perturbed):

    SCORE_mean(v) = (1 / |F|) * sum_{j in F} c~_j(v)

    F    the predictors of the primary model (rf_without_pagerank):
         degree, betweenness, closeness, kcore      (|F| = 4, FEATURE_SET=full)
         degree, betweenness, kcore                 (|F| = 3, FEATURE_SET=no_closeness)
         PageRank is never part of F (it is the target of the forest).
    c~_j centrality j scaled with the ORIGINAL frozen Min-Max scaler
         (scaling.apply_scaler). Values are NOT clipped and the scaler is
         NOT refitted, exactly as for the forest inputs.

Zero-range columns: sklearn's MinMaxScaler replaces a zero range by 1, so such a
column becomes (x - min) and still contributes; this matches what the forest sees.

This module is deliberately separate from experiment.METHODS so that the
original cached arrays, their metadata and the reported tables stay valid. The
mean score of a perturbed graph is rebuilt from the cached natural-unit
centrality columns (the single-centrality baselines are stored raw, see D12)
and the frozen scaler; `score_graph` gives the same value directly from a graph
and is used by the tests to prove that both paths agree.

Unit of the score: "mean of frozen-scaled centralities" (dimensionless). It is
not converted back to PageRank units because it does not predict PageRank. CV is
shift-sensitive, so compare the CV of this method mainly with itself across
settings and rely on rank-based metrics for comparisons between methods.
"""
import numpy as np
import pandas as pd

from . import features, model, scaling

METHOD = "mean_aggregation"
VERSION = 1  # bump if the definition of the score changes


def predictors():
    """Predictor set F: exactly the inputs of the primary model, never PageRank."""
    cols = list(model.MODEL_ROLES[model.PRIMARY_MODEL]["features"])
    assert model.TARGET not in cols, "PageRank must not be part of the mean aggregation"
    return cols


def _scaler_columns(scaler):
    return list(scaler.feature_names_in_)


def mean_from_raw(raw, scaler, cols=None):
    """SCORE_mean for every row of a natural-unit centrality table.

    raw    DataFrame (papers x centralities) in natural units; must contain every
           column the scaler was fitted on (PageRank included - it is needed by
           the scaler's column layout but is not averaged).
    Returns a Series indexed like `raw`.
    """
    cols = predictors() if cols is None else list(cols)
    layout = _scaler_columns(scaler)
    missing = [c for c in layout if c not in raw.columns]
    if missing:
        raise KeyError(f"raw table lacks scaler columns {missing}")
    unknown = [c for c in cols if c not in layout]
    if unknown:
        raise KeyError(f"predictors {unknown} are not scaler columns {layout}")
    scaled = scaling.apply_scaler(scaler, raw[layout])
    return scaled[cols].mean(axis=1).rename(METHOD)


def score_graph(g, scaler, cols=None):
    """Direct path: compute centralities of graph g and return SCORE_mean (Series)."""
    return mean_from_raw(features.compute_features(g), scaler, cols)


def mean_from_cached(scores, methods, scaler, cols=None):
    """Rebuild SCORE_mean for every run of a cached setting array.

    scores   array (K runs x papers x methods) as written by experiment.run_all
    methods  list of method names for the last axis (experiment.METHODS)
    Returns array (K runs x papers).

    The single-centrality method columns hold the raw centralities, so the
    columns needed by the scaler are taken from there by name (never by index).
    """
    layout = _scaler_columns(scaler)
    missing = [c for c in layout if c not in methods]
    if missing:
        raise KeyError(f"cached array lacks raw centrality columns {missing}")
    idx = [list(methods).index(c) for c in layout]
    out = np.empty(scores.shape[:2], dtype=np.float64)
    for run in range(scores.shape[0]):
        raw = pd.DataFrame(scores[run][:, idx], columns=layout)
        out[run] = mean_from_raw(raw, scaler, cols).to_numpy()
    return out


def base_from_cached(base_scores, scaler, cols=None):
    """SCORE_mean on the original graph from runs/base_scores.csv (natural units)."""
    return mean_from_raw(base_scores, scaler, cols)


def append_method(scores, methods, mean_runs):
    """Return (scores + one extra method column, methods + [METHOD]) without touching the input."""
    extended = np.concatenate([scores, mean_runs[:, :, None]], axis=2)
    return extended, list(methods) + [METHOD]
