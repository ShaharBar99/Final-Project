"""Evaluate PageRank fidelity and ranking resolution across cached runs (Phase B, Proposal 3).

Reads the cached experiment arrays (results/<run>/runs/), appends mean_aggregation
using the verified frozen scaler, and evaluates all methods for:
  * self-stability      Stab_{i,k} = rho(rank_{G,i}, rank_{G^p_k,i})
  * PageRank fidelity   Fid_{i,k}  = rho(rank_{G^p_k,i}, rank_{G,PR})
  * baseline fidelity   Fid_{i,0}  = rho(rank_{G,i}, rank_{G,PR})
  * ranking resolution  unique_count, resolution, tie_fraction, largest_tie_fraction

Nothing in the original caches or tables is modified; outputs go to
results/<run>/extensions/fidelity/.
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
    fidelity,
    mean_aggregation,
    mean_aggregation_analysis as maa,
    model,
    perturb,
)

OUT_DIR = config.RESULTS_DIR / "extensions" / "fidelity"
METRICS = ["stability", "fidelity", "unique_count", "resolution", "tie_fraction", "largest_tie_fraction"]

METHOD_STYLE = {
    model.PRIMARY_MODEL: ("RF (primary)", "#2b7a5b", "o", 70),
    mean_aggregation.METHOD: ("Mean aggr.", "#2c5f8a", "s", 65),
    "pagerank": ("PageRank", "#b67c2c", "D", 65),
    "degree": ("Degree", "#7b4f9d", "^", 55),
    "closeness": ("Closeness", "#c4534a", "v", 55),
    "betweenness": ("Betweenness", "#8c6d53", "P", 55),
    "kcore": ("k-core", "#6b7d8c", "X", 55),
    model.CONTROL_MODEL: ("RF (control)", "#999999", "*", 75),
}


def comparison_pairs(methods):
    """Descriptive paired comparisons (a - b), focused on RF vs Mean vs PageRank."""
    candidates = [
        (model.PRIMARY_MODEL, mean_aggregation.METHOD),
        (model.PRIMARY_MODEL, fidelity.REFERENCE_METHOD),
        (mean_aggregation.METHOD, fidelity.REFERENCE_METHOD),
        (model.CONTROL_MODEL, mean_aggregation.METHOD),
        (model.CONTROL_MODEL, fidelity.REFERENCE_METHOD),
    ]
    for b in experiment.BASELINE_METHODS:
        if b != fidelity.REFERENCE_METHOD:
            candidates.append((mean_aggregation.METHOD, b))
    return [(a, b) for a, b in candidates if a in methods and b in methods]


def verify_pagerank_identities(baseline, per_run):
    """Enforce Proposal 3 validation checks on PageRank."""
    ref = fidelity.REFERENCE_METHOD
    pr_base = baseline.loc[baseline["method"] == ref, "baseline_fidelity"].item()
    pr_unique = baseline.loc[baseline["method"] == ref, "unique_count"].item()
    if pr_unique > 1:
        assert abs(pr_base - 1.0) < 1e-12, f"baseline PageRank fidelity expected 1.0, got {pr_base}"

    pr_rows = per_run[per_run["method"] == ref]
    stab = pr_rows["stability"].to_numpy(dtype=float)
    fid = pr_rows["fidelity"].to_numpy(dtype=float)
    both_nan = np.isnan(stab) & np.isnan(fid)
    close = np.isclose(stab, fid, rtol=0, atol=1e-12)
    assert np.all(both_nan | close), "PageRank fidelity must equal PageRank self-stability on every run"


def evaluate_run(scaler, runs_dir=None, kinds=perturb.KINDS, levels=experiment.LEVELS):
    """Evaluate baseline + all perturbation settings for the active run."""
    runs_dir = experiment.RUNS_DIR if runs_dir is None else runs_dir
    base = maa.load_base_scores(runs_dir)
    maa.check_scaler_matches(runs_dir / "base_scores.csv", scaler)

    ext_base = base.copy()
    ext_base[mean_aggregation.METHOD] = mean_aggregation.base_from_cached(base, scaler).to_numpy()
    baseline = fidelity.baseline_fidelity_and_resolution(ext_base)

    per_run_all, sources = [], {}
    for kind in kinds:
        for level in levels:
            path = runs_dir / f"{experiment.setting_name(kind, level)}.npz"
            maa.check_scaler_matches(path, scaler)
            scores, nodes, methods = experiment.load_setting(kind, level, runs_dir=runs_dir)
            assert nodes == list(base.index), "paper order differs from base scores"
            assert methods == list(base.columns), "method columns differ from base scores"

            mean_runs = mean_aggregation.mean_from_cached(scores, methods, scaler)
            ext_scores, ext_methods = mean_aggregation.append_method(scores, methods, mean_runs)

            df = fidelity.evaluate_setting_fidelity(ext_scores, ext_base, ext_methods)
            df.insert(0, "level", level)
            df.insert(0, "kind", kind)
            per_run_all.append(df)
            sources[path.name] = cache_metadata.file_sha256(path)

    per_run = pd.concat(per_run_all, ignore_index=True)
    verify_pagerank_identities(baseline, per_run)

    return {
        "baseline": baseline,
        "per_run": per_run,
        "summary": summarize(per_run, baseline),
        "paired": paired_differences(per_run),
        "sources": sources,
    }


def summarize(per_run, baseline, metrics=METRICS):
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


def paired_differences(per_run, metrics=("fidelity", "stability")):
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


def plot_stability_fidelity(summary, out_path, dataset=None, feature_set=None):
    """Compact 3x3 small-multiples scatter plot: Stability vs. PageRank Fidelity (measured data)."""
    dataset = config.DATASET if dataset is None else dataset
    feature_set = config.FEATURE_SET if feature_set is None else feature_set
    kinds = [k for k in perturb.KINDS if k in set(summary["kind"])]
    levels = [l for l in experiment.LEVELS if l in set(summary["level"])]

    fig, axes = plt.subplots(len(kinds), len(levels), figsize=(11.5, 9.5), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    kind_labels = {"remove": "Edge removal", "add_random": "Random addition", "add_dag": "DAG addition"}

    handles, labels = [], []
    for r, kind in enumerate(kinds):
        for c, level in enumerate(levels):
            ax = axes[r, c]
            sub = summary[(summary["kind"] == kind) & (summary["level"] == level)]
            ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#c2ccd4", zorder=1)
            ax.grid(True, color="#e6edf2", lw=0.7, zorder=0)
            for method, (label, color, marker, size) in METHOD_STYLE.items():
                row = sub[sub["method"] == method]
                if row.empty:
                    continue
                x = row["fidelity_mean"].iloc[0]
                y = row["stability_mean"].iloc[0]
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
        f"Measured Stability vs. PageRank Fidelity — {dataset} ({feature_set}, K=30)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_outputs(result, out_dir=None):
    out_dir = OUT_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result["baseline"].to_csv(out_dir / "baseline_fidelity_resolution.csv", index=False)
    result["per_run"].to_csv(out_dir / "per_run_fidelity.csv", index=False)
    result["summary"].to_csv(out_dir / "fidelity_summary.csv", index=False)
    result["paired"].to_csv(out_dir / "paired_fidelity_differences.csv", index=False)
    plot_stability_fidelity(result["summary"], out_dir / "stability_fidelity.png")
    provenance = {
        "extension": "fidelity_and_resolution",
        "version": fidelity.VERSION,
        "dataset": config.DATASET,
        "feature_set": config.FEATURE_SET,
        "reference_method": fidelity.REFERENCE_METHOD,
        "mean_aggregation_predictors": mean_aggregation.predictors(),
        "definition": (
            "tie-aware Spearman vs original PageRank (fidelity) and own baseline (stability); "
            "resolution/tie fractions after 12-significant-digit rounding; undefined preserved as NaN"
        ),
        "source_npz_sha256": result["sources"],
        "dependencies": cache_metadata.dependency_versions(),
    }
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    return out_dir
