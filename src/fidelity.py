"""Proposal 3 (Phase B extension) - Fidelity to original PageRank & ranking resolution.

Advisor question: does a method preserve the intended ranking (original PageRank),
rather than merely preserve its own output?

Definitions (for method i, perturbation repetition k on graph G^p_k, original graph G):

    Stab_{i,k}       = rho(rank_{G,i}, rank_{G^p_k, i})
    Fid_{i,k}        = rho(rank_{G^p_k, i}, rank_{G, PR})
    Fid_{i,0}        = rho(rank_{G,i}, rank_{G, PR})

    Resolution_{i,k} = U_{i,k} / N
    TieFraction_{i,k} = (sum_{g: n_g > 1} n_g) / N
    LargestTie_{i,k}  = max_g(n_g) / N

where:
  * rank uses ranking.to_ranking (12-significant-digit rounding, average ranks).
  * rho is tie-aware Spearman rank correlation (scipy.stats.spearmanr); constant
    rankings produce NaN (preserved as undefined, never replaced with 0 or 1).
  * U is the number of distinct scores after ranking.round_scores (12 sig digits),
    N is the number of nodes, and n_g is the size of tie group g.

Sanity identities:
  * For PageRank itself, Fid_{PR,k} == Stab_{PR,k} for every repetition k.
  * Baseline PageRank fidelity Fid_{PR,0} == 1.0 whenever its ranking is non-constant.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import model, ranking

VERSION = 1
REFERENCE_METHOD = model.TARGET  # "pagerank"


def spearman_or_nan(ranks_a, ranks_b):
    """Tie-aware Spearman correlation; preserves constant-input undefined as NaN."""
    a = np.asarray(ranks_a, dtype=float)
    b = np.asarray(ranks_b, dtype=float)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def resolution_stats(scores):
    """Distinct-score count and tie diagnostics after 12-significant-digit rounding.

    Returns dict with:
        unique_count          U (int)
        resolution            U / N
        tie_fraction          fraction of nodes in tie groups of size > 1
        largest_tie_fraction  max_g(n_g) / N
    """
    rounded = ranking.round_scores(pd.Series(scores))
    n = len(rounded)
    if n == 0:
        return {
            "unique_count": 0,
            "resolution": float("nan"),
            "tie_fraction": float("nan"),
            "largest_tie_fraction": float("nan"),
        }
    counts = rounded.value_counts(dropna=False).to_numpy()
    unique_count = int(len(counts))
    tied_nodes = int(counts[counts > 1].sum())
    largest = int(counts.max())
    return {
        "unique_count": unique_count,
        "resolution": unique_count / n,
        "tie_fraction": tied_nodes / n,
        "largest_tie_fraction": largest / n,
    }


def baseline_fidelity_and_resolution(base_scores, reference=REFERENCE_METHOD):
    """Baseline fidelity Fid_{i,0} and resolution diagnostics on the original graph G.

    base_scores : DataFrame (papers x methods), including `reference` (pagerank).
    Returns DataFrame with one row per method.
    """
    if reference not in base_scores.columns:
        raise KeyError(f"reference column {reference!r} missing from base_scores")
    ref_ranks = ranking.to_ranking(base_scores[reference]).to_numpy()
    rows = []
    for method in base_scores.columns:
        ranks = ranking.to_ranking(base_scores[method]).to_numpy()
        res = resolution_stats(base_scores[method])
        rows.append({
            "method": method,
            "baseline_fidelity": spearman_or_nan(ranks, ref_ranks),
            **res,
        })
    return pd.DataFrame(rows)


def evaluate_setting_fidelity(scores, base_scores, methods, reference=REFERENCE_METHOD):
    """Per-repetition self-stability, PageRank fidelity and resolution for one setting.

    scores      : array (K runs x papers x methods)
    base_scores : DataFrame (papers x methods) on the original graph, same paper order
    methods     : sequence of method names matching the last axis of `scores`
    Returns DataFrame with one row per (method, run).
    """
    if reference not in base_scores.columns:
        raise KeyError(f"reference column {reference!r} missing from base_scores")
    ref_ranks = ranking.to_ranking(base_scores[reference]).to_numpy()
    rows = []
    for m, method in enumerate(methods):
        base_ranks = ranking.to_ranking(base_scores[method]).to_numpy()
        for run in range(scores.shape[0]):
            run_series = pd.Series(scores[run, :, m])
            run_ranks = ranking.to_ranking(run_series).to_numpy()
            res = resolution_stats(run_series)
            rows.append({
                "method": method,
                "run": run,
                "stability": spearman_or_nan(base_ranks, run_ranks),
                "fidelity": spearman_or_nan(run_ranks, ref_ranks),
                **res,
            })
    return pd.DataFrame(rows)
