"""Evaluate mean aggregation next to the existing methods (Phase B, Proposal 1).

Reads the cached experiment arrays of one run (results/<run>/runs/), appends the
mean-aggregation score rebuilt with the frozen scaler, and evaluates every
method with the SAME stability code (stability.evaluate_setting). Nothing in
the original caches or tables is modified; outputs go to
results/<run>/extensions/mean_aggregation/.

Comparisons are paired: within a (kind, level, run) every method is scored on
the very same perturbed graph, so per-run differences are meaningful.
These are descriptive paired comparisons, not formal significance tests.
"""
import json

import numpy as np
import pandas as pd

from . import cache_metadata, config, experiment, mean_aggregation, model, perturb, stability

OUT_DIR = config.RESULTS_DIR / "extensions" / "mean_aggregation"
METRICS = ["spearman", "kendall", "spearman_top10pct", "top10pct_kept", "top100_kept", "top1000_kept"]
TOP_SHARE = 0.10


def load_base_scores(runs_dir):
    return pd.read_csv(runs_dir / "base_scores.csv", index_col="paper_id", dtype={"paper_id": str})


def check_scaler_matches(path, scaler):
    """The frozen scaler must be the one the cached run was produced with."""
    payload = cache_metadata.validate_metadata(path)
    expected = payload["spec"].get("scaler_fingerprint")
    actual = cache_metadata.scaler_fingerprint(scaler)
    if expected != actual:
        raise cache_metadata.CacheValidationError(
            f"scaler does not match the one recorded for {path} ({actual} != {expected})")
    return payload


def evaluate_setting_with_mean(scores, methods, base, scaler, top_ks=(100, 1000)):
    """Append mean aggregation to one setting and evaluate all methods.

    scores  (K x papers x methods) cached natural-unit array
    base    DataFrame (papers x methods) original-graph scores, same paper order
    Returns (per_run, cv, zero_share, mean_runs, ext_base) where ext_base is
    `base` plus the mean-aggregation column.
    """
    mean_runs = mean_aggregation.mean_from_cached(scores, methods, scaler)
    ext_scores, ext_methods = mean_aggregation.append_method(scores, methods, mean_runs)
    ext_base = base.copy()
    ext_base[mean_aggregation.METHOD] = mean_aggregation.base_from_cached(base, scaler).to_numpy()

    # top-10 % retention uses the same "rank <= share * N" rule as spearman_top10pct
    k10 = float(TOP_SHARE * len(ext_base))
    per_run, cv = stability.evaluate_setting(ext_scores, ext_base, ext_methods,
                                             top_ks=tuple(top_ks) + (k10,), top_share=TOP_SHARE)
    per_run = per_run.rename(columns={f"top{k10}_kept": "top10pct_kept"})
    zero = {m: stability.zero_mean_share(ext_scores[:, :, i]) for i, m in enumerate(ext_methods)}
    return per_run, cv, zero, mean_runs, ext_base


def evaluate_run(scaler, runs_dir=None, kinds=perturb.KINDS, levels=experiment.LEVELS):
    """All settings of the active run. Returns dict of DataFrames + provenance."""
    runs_dir = experiment.RUNS_DIR if runs_dir is None else runs_dir
    base = load_base_scores(runs_dir)
    check_scaler_matches(runs_dir / "base_scores.csv", scaler)

    per_run_all, cv_rows, sources = [], [], {}
    ext_base = None
    for kind in kinds:
        for level in levels:
            path = runs_dir / f"{experiment.setting_name(kind, level)}.npz"
            check_scaler_matches(path, scaler)
            scores, nodes, methods = experiment.load_setting(kind, level, runs_dir=runs_dir)
            assert nodes == list(base.index), "paper order differs from base scores"
            assert methods == list(base.columns), "method columns differ from base scores"
            per_run, cv, zero, _, ext_base = evaluate_setting_with_mean(scores, methods, base, scaler)
            per_run.insert(0, "level", level)
            per_run.insert(0, "kind", kind)
            per_run_all.append(per_run)
            summary = stability.cv_summary(cv, ext_base, zero)
            summary.insert(0, "level", level)
            summary.insert(0, "kind", kind)
            cv_rows.append(summary.rename_axis("method").reset_index())
            sources[path.name] = cache_metadata.file_sha256(path)
    per_run = pd.concat(per_run_all, ignore_index=True)
    return {
        "per_run": per_run,
        "summary": summarize(per_run),
        "paired": paired_differences(per_run),
        "cv_summary": pd.concat(cv_rows, ignore_index=True),
        "base_mean": ext_base[[mean_aggregation.METHOD]],
        "sources": sources,
    }


def summarize(per_run, metrics=METRICS):
    """Mean, population SD and number of valid (non-NaN) runs per (kind, level, method)."""
    rows = []
    for (kind, level, method), grp in per_run.groupby(["kind", "level", "method"], sort=False):
        row = {"kind": kind, "level": level, "method": method}
        for metric in metrics:
            values = grp[metric].to_numpy(dtype=float)
            valid = values[~np.isnan(values)]
            row[f"{metric}_mean"] = valid.mean() if len(valid) else np.nan
            row[f"{metric}_std"] = valid.std() if len(valid) else np.nan  # population SD (ddof=0)
            row[f"{metric}_n"] = len(valid)
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_pairs(methods):
    """(a, b) pairs reported as a - b: learned vs mean, then mean vs every single centrality."""
    pairs = [(model.PRIMARY_MODEL, mean_aggregation.METHOD), (model.CONTROL_MODEL, mean_aggregation.METHOD)]
    pairs += [(mean_aggregation.METHOD, b) for b in experiment.BASELINE_METHODS if b in methods]
    return [(a, b) for a, b in pairs if a in methods and b in methods]


def paired_differences(per_run, metrics=("spearman", "kendall", "spearman_top10pct", "top10pct_kept")):
    """Per (kind, level, pair, metric): mean / SD of per-run differences a - b and win counts.

    A run counts only when both values are defined. wins = a > b, losses = a < b.
    """
    rows = []
    methods = set(per_run["method"])
    for (kind, level), grp in per_run.groupby(["kind", "level"], sort=False):
        wide = {m: g.set_index("run") for m, g in grp.groupby("method")}
        for a, b in comparison_pairs(methods):
            for metric in metrics:
                diff = (wide[a][metric] - wide[b][metric]).dropna()
                rows.append({
                    "kind": kind, "level": level, "a": a, "b": b, "metric": metric,
                    "mean_diff": diff.mean() if len(diff) else np.nan,
                    "std_diff": diff.std(ddof=0) if len(diff) else np.nan,
                    "n": len(diff),
                    "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                    "losses": int((diff < 0).sum()),
                })
    return pd.DataFrame(rows)


def write_outputs(result, out_dir=None):
    out_dir = OUT_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result["per_run"].to_csv(out_dir / "per_run_metrics.csv", index=False)
    result["summary"].to_csv(out_dir / "ranking_stability.csv", index=False)
    result["paired"].to_csv(out_dir / "paired_differences.csv", index=False)
    result["cv_summary"].to_csv(out_dir / "cv_summary.csv", index=False)
    result["base_mean"].to_csv(out_dir / "base_mean_scores.csv", index_label="paper_id")
    provenance = {
        "extension": "mean_aggregation", "version": mean_aggregation.VERSION,
        "dataset": config.DATASET, "feature_set": config.FEATURE_SET,
        "predictors": mean_aggregation.predictors(),
        "definition": "mean of frozen Min-Max scaled primary-model predictors; no PageRank, no clipping, no refit",
        "top_share": TOP_SHARE,
        "source_npz_sha256": result["sources"],
        "dependencies": cache_metadata.dependency_versions(),
    }
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    return out_dir
