"""Evaluate Proposal 2 (max_features=2 RF + permutation importance) in the full 9-method comparison.

Reads the cached experiment runs (results/<run>/runs/), appends both
mean_aggregation (Proposal 1) and rf_without_pagerank_mf2 (Proposal 2), and
evaluates all 9 methods (8 in no_closeness) for stability, top-10% retention,
PageRank fidelity, resolution, node CV, and paired per-run differences.

Also compares held-out R^2, held-out Spearman, impurity importance and
held-out permutation importance (scoring=r2, 30 repeats, fixed seed) between
max_features=1.0 and max_features=2.

Nothing in the original caches or tables is modified; outputs go to
results/<run>/extensions/feature_subsets/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import (
    cache_metadata,
    config,
    experiment,
    feature_subsets,
    fidelity,
    fidelity_analysis as fa,
    mean_aggregation,
    mean_aggregation_analysis as maa,
    model,
    perturb,
    stability,
)

OUT_DIR = config.RESULTS_DIR / "extensions" / "feature_subsets"
TOP_SHARE = 0.10
SUMMARY_METRICS = [
    "spearman",
    "kendall",
    "spearman_top10pct",
    "top10pct_kept",
    "fidelity",
    "unique_count",
    "resolution",
    "tie_fraction",
    "largest_tie_fraction",
]
PAIRED_METRICS = ("spearman", "kendall", "spearman_top10pct", "top10pct_kept", "fidelity")

METHOD_STYLE_9 = {
    model.PRIMARY_MODEL: ("RF (mf=1.0)", "#2b7a5b", "o", 68),
    feature_subsets.METHOD: ("RF (mf=2)", "#17a398", "h", 78),
    mean_aggregation.METHOD: ("Mean aggr.", "#2c5f8a", "s", 62),
    "pagerank": ("PageRank", "#b67c2c", "D", 62),
    "degree": ("Degree", "#7b4f9d", "^", 52),
    "closeness": ("Closeness", "#c4534a", "v", 52),
    "betweenness": ("Betweenness", "#8c6d53", "P", 52),
    "kcore": ("k-core", "#6b7d8c", "X", 52),
    model.CONTROL_MODEL: ("RF (control)", "#999999", "*", 70),
}


def comparison_pairs(methods):
    """Descriptive paired comparisons (a - b), focused on H2 (mf=2 vs mf=1.0) and key baselines."""
    candidates = [
        (feature_subsets.METHOD, model.PRIMARY_MODEL),
        (feature_subsets.METHOD, mean_aggregation.METHOD),
        (feature_subsets.METHOD, fidelity.REFERENCE_METHOD),
        (model.PRIMARY_MODEL, mean_aggregation.METHOD),
        (model.PRIMARY_MODEL, fidelity.REFERENCE_METHOD),
    ]
    return [(a, b) for a, b in candidates if a in methods and b in methods]


def evaluate_setting_9methods(scores, methods, base, scaler, subset_forest, top_ks=(100, 1000)):
    """Append mean_aggregation and rf_without_pagerank_mf2 to one setting and evaluate all metrics."""
    mean_runs = mean_aggregation.mean_from_cached(scores, methods, scaler)
    mf2_runs = feature_subsets.predict_from_cached(subset_forest, scores, methods, scaler)

    ext_scores = np.concatenate([scores, mean_runs[:, :, None], mf2_runs[:, :, None]], axis=2)
    ext_methods = list(methods) + [mean_aggregation.METHOD, feature_subsets.METHOD]

    ext_base = base.copy()
    ext_base[mean_aggregation.METHOD] = mean_aggregation.base_from_cached(base, scaler).to_numpy()
    ext_base[feature_subsets.METHOD] = feature_subsets.base_from_cached(subset_forest, base, scaler).to_numpy()

    k10 = float(TOP_SHARE * len(ext_base))
    stab_df, cv = stability.evaluate_setting(
        ext_scores, ext_base, ext_methods, top_ks=tuple(top_ks) + (k10,), top_share=TOP_SHARE
    )
    stab_df = stab_df.rename(columns={f"top{k10}_kept": "top10pct_kept"})

    fid_df = fidelity.evaluate_setting_fidelity(ext_scores, ext_base, ext_methods)
    merged = stab_df.merge(fid_df.drop(columns=["stability"]), on=["method", "run"], how="left")
    zero = {m: stability.zero_mean_share(ext_scores[:, :, i]) for i, m in enumerate(ext_methods)}
    return merged, cv, zero, ext_base, ext_methods


def evaluate_run(scaler, x_scaled, baseline_forest, subset_forest,
                 runs_dir=None, kinds=perturb.KINDS, levels=experiment.LEVELS,
                 seed=config.SEED, max_features=feature_subsets.MAX_FEATURES):
    """Run full Proposal 2 evaluation (held-out importance + all cached perturbation settings)."""
    feature_subsets.verify_only_max_features_differs(
        baseline_forest, subset_forest, expected_max_features=max_features
    )

    cols = feature_subsets.predictors()
    holdout_metrics, feature_imp = feature_subsets.holdout_importance_comparison(
        x_scaled[cols], x_scaled[model.TARGET],
        full_baseline_forest=baseline_forest,
        full_subset_forest=subset_forest,
        seed=seed,
        max_features=max_features,
    )

    runs_dir = experiment.RUNS_DIR if runs_dir is None else runs_dir
    base = maa.load_base_scores(runs_dir)
    maa.check_scaler_matches(runs_dir / "base_scores.csv", scaler)

    ext_base_ref = base.copy()
    ext_base_ref[mean_aggregation.METHOD] = mean_aggregation.base_from_cached(base, scaler).to_numpy()
    ext_base_ref[feature_subsets.METHOD] = feature_subsets.base_from_cached(subset_forest, base, scaler).to_numpy()
    baseline_table = fidelity.baseline_fidelity_and_resolution(ext_base_ref)

    per_run_all, cv_rows, sources = [], [], {}
    for kind in kinds:
        for level in levels:
            path = runs_dir / f"{experiment.setting_name(kind, level)}.npz"
            maa.check_scaler_matches(path, scaler)
            scores, nodes, methods = experiment.load_setting(kind, level, runs_dir=runs_dir)
            assert nodes == list(base.index), "paper order differs from base scores"
            assert methods == list(base.columns), "method columns differ from base scores"

            per_run, cv, zero, ext_base, _ = evaluate_setting_9methods(
                scores, methods, base, scaler, subset_forest
            )
            per_run.insert(0, "level", level)
            per_run.insert(0, "kind", kind)
            per_run_all.append(per_run)

            cv_sum = stability.cv_summary(cv, ext_base, zero)
            cv_sum.insert(0, "level", level)
            cv_sum.insert(0, "kind", kind)
            cv_rows.append(cv_sum.rename_axis("method").reset_index())
            sources[path.name] = cache_metadata.file_sha256(path)

    per_run = pd.concat(per_run_all, ignore_index=True)
    # Verify PageRank fidelity == self-stability identity on the unified table
    pr_check = per_run.rename(columns={"spearman": "stability"})
    fa.verify_pagerank_identities(baseline_table, pr_check)

    return {
        "baseline": baseline_table,
        "holdout_metrics": holdout_metrics,
        "feature_importance": feature_imp,
        "per_run": per_run,
        "summary": summarize(per_run, baseline_table),
        "paired": paired_differences(per_run),
        "cv_summary": pd.concat(cv_rows, ignore_index=True),
        "sources": sources,
    }


def summarize(per_run, baseline, metrics=SUMMARY_METRICS):
    """Mean, population SD (ddof=0) and valid count per (kind, level, method)."""
    base_fid = baseline.set_index("method")["baseline_fidelity"].to_dict()
    rows = []
    for (kind, level, method), grp in per_run.groupby(["kind", "level", "method"], sort=False):
        row = {
            "kind": kind,
            "level": level,
            "method": method,
            "baseline_fidelity": base_fid.get(method, float("nan")),
        }
        for metric in metrics:
            values = grp[metric].to_numpy(dtype=float)
            valid = values[~np.isnan(values)]
            row[f"{metric}_mean"] = float(valid.mean()) if len(valid) else float("nan")
            row[f"{metric}_std"] = float(valid.std(ddof=0)) if len(valid) else float("nan")
            row[f"{metric}_n"] = int(len(valid))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(per_run, metrics=PAIRED_METRICS):
    """Per (kind, level, pair, metric): mean / SD of per-run differences a - b and win counts."""
    rows = []
    methods = set(per_run["method"])
    for (kind, level), grp in per_run.groupby(["kind", "level"], sort=False):
        wide = {m: g.set_index("run") for m, g in grp.groupby("method")}
        for a, b in comparison_pairs(methods):
            for metric in metrics:
                diff = (wide[a][metric] - wide[b][metric]).dropna()
                rows.append({
                    "kind": kind, "level": level, "a": a, "b": b, "metric": metric,
                    "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
                    "std_diff": float(diff.std(ddof=0)) if len(diff) else float("nan"),
                    "n": int(len(diff)),
                    "wins": int((diff > 0).sum()),
                    "ties": int((diff == 0).sum()),
                    "losses": int((diff < 0).sum()),
                })
    return pd.DataFrame(rows)


def plot_stability_fidelity_9methods(summary, out_path, dataset=None, feature_set=None):
    """Compact 3x3 small-multiples scatter plot for all 9 (or 8) methods."""
    dataset = config.DATASET if dataset is None else dataset
    feature_set = config.FEATURE_SET if feature_set is None else feature_set
    kinds = [k for k in perturb.KINDS if k in set(summary["kind"])]
    levels = [l for l in experiment.LEVELS if l in set(summary["level"])]

    fig, axes = plt.subplots(len(kinds), len(levels), figsize=(11.5, 9.8), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    kind_labels = {"remove": "Edge removal", "add_random": "Random addition", "add_dag": "DAG addition"}

    handles, labels = [], []
    for r, kind in enumerate(kinds):
        for c, level in enumerate(levels):
            ax = axes[r, c]
            sub = summary[(summary["kind"] == kind) & (summary["level"] == level)]
            ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#c2ccd4", zorder=1)
            ax.grid(True, color="#e6edf2", lw=0.7, zorder=0)
            for method, (label, color, marker, size) in METHOD_STYLE_9.items():
                row = sub[sub["method"] == method]
                if row.empty:
                    continue
                x = row["fidelity_mean"].iloc[0]
                y = row["spearman_mean"].iloc[0]
                sc = ax.scatter(x, y, c=color, marker=marker, s=size, edgecolor="white",
                                linewidth=0.6, zorder=3, label=label)
                if r == 0 and c == 0:
                    handles.append(sc)
                    labels.append(label)
            if r == 0:
                ax.set_title(f"{int(round(level * 100))}% perturbation", fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{kind_labels.get(kind, kind)}\nSelf-stability (Spearman)", fontsize=9.5)
            if r == len(kinds) - 1:
                ax.set_xlabel("Fidelity to original PageRank (Spearman)", fontsize=9.5)
            ax.set_xlim(0.0, 1.03)
            ax.set_ylim(0.20, 1.03)

    fig.suptitle(
        f"Measured Stability vs. PageRank Fidelity (All Methods) — {dataset} ({feature_set}, K=30)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(feature_imp, out_path, dataset=None, feature_set=None):
    """Side-by-side comparison: impurity importance vs held-out permutation importance (mf=1.0 vs mf=2)."""
    dataset = config.DATASET if dataset is None else dataset
    feature_set = config.FEATURE_SET if feature_set is None else feature_set

    feats = list(dict.fromkeys(feature_imp["feature"]))
    x = np.arange(len(feats))
    width = 0.36

    base = feature_imp[feature_imp["method"] == model.PRIMARY_MODEL].set_index("feature").loc[feats]
    sub = feature_imp[feature_imp["method"] == feature_subsets.METHOD].set_index("feature").loc[feats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    ax1.bar(x - width / 2, base["impurity_importance_full"], width, label="RF (mf=1.0)", color="#2b7a5b")
    ax1.bar(x + width / 2, sub["impurity_importance_full"], width, label="RF (mf=2)", color="#17a398")
    ax1.set_title("Impurity-based importance (full graph)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean decrease in impurity (share)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(feats)
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", color="#e6edf2", lw=0.8)
    ax1.legend(frameon=True, fontsize=9)

    ax2.bar(
        x - width / 2, base["permutation_importance_mean"], width,
        yerr=base["permutation_importance_std"], capsize=3,
        label="RF (mf=1.0)", color="#2b7a5b",
    )
    ax2.bar(
        x + width / 2, sub["permutation_importance_mean"], width,
        yerr=sub["permutation_importance_std"], capsize=3,
        label="RF (mf=2)", color="#17a398",
    )
    ax2.axhline(0, color="#526575", lw=0.8)
    ax2.set_title("Held-out permutation importance (R² drop, 30 repeats)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Mean R² decrease (± SD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(feats)
    ax2.grid(axis="y", color="#e6edf2", lw=0.8)
    ax2.legend(frameon=True, fontsize=9)

    fig.suptitle(
        f"Feature Importance Comparison — {dataset} ({feature_set})",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_outputs(result, out_dir=None):
    out_dir = OUT_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result["baseline"].to_csv(out_dir / "baseline_summary.csv", index=False)
    result["holdout_metrics"].to_csv(out_dir / "holdout_metrics.csv", index=False)
    result["feature_importance"].to_csv(out_dir / "feature_importance.csv", index=False)
    result["per_run"].to_csv(out_dir / "per_run_metrics.csv", index=False)
    result["summary"].to_csv(out_dir / "summary.csv", index=False)
    result["paired"].to_csv(out_dir / "paired_differences.csv", index=False)
    result["cv_summary"].to_csv(out_dir / "cv_summary.csv", index=False)
    plot_stability_fidelity_9methods(result["summary"], out_dir / "stability_fidelity_9methods.png")
    plot_feature_importance(result["feature_importance"], out_dir / "feature_importance_comparison.png")
    provenance = {
        "extension": "feature_subsets_mf2",
        "version": feature_subsets.VERSION,
        "dataset": config.DATASET,
        "feature_set": config.FEATURE_SET,
        "method": feature_subsets.METHOD,
        "max_features": feature_subsets.MAX_FEATURES,
        "predictors": feature_subsets.predictors(),
        "forest_settings": feature_subsets.forest_settings(),
        "holdout_test_size": feature_subsets.HOLDOUT_TEST_SIZE,
        "permutation_repeats": feature_subsets.PERMUTATION_REPEATS,
        "permutation_scoring": feature_subsets.PERMUTATION_SCORING,
        "seed": config.SEED,
        "source_npz_sha256": result["sources"],
        "dependencies": cache_metadata.dependency_versions(),
    }
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    return out_dir
