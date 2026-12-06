"""Phase B, Proposal 2 - random feature subsets (max_features=2) & held-out permutation importance.

    python scripts/run_feature_subsets.py                 # active run (env vars, like run_pipeline.py)
    CITATION_DATASET=cora FEATURE_SET=no_closeness python scripts/run_feature_subsets.py
    python scripts/run_feature_subsets.py --all           # all six configurations + overview table

Needs results/<run>/runs/ (cached natural-unit arrays), data/processed/<run>/scaler.joblib,
and data/processed/<run>/features_scaled.csv. Trains ONLY the additional max_features=2 model
(no centrality recomputation). Existing caches and tables are only read.

Writes results/<run>/extensions/feature_subsets/ and, with --all,
results/extensions/feature_subsets_overview.csv.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CONFIGS = [(d, f) for d in ("pubmed", "cora", "citeseer") for f in ("full", "no_closeness")]


def run_one():
    import joblib
    import numpy as np
    import pandas as pd

    from src import (
        config,
        experiment,
        feature_subsets,
        feature_subsets_analysis as fsa,
        model,
    )

    cols = feature_subsets.predictors()
    print(f"dataset={config.DATASET} feature_set={config.FEATURE_SET} "
          f"predictors={cols} max_features={feature_subsets.MAX_FEATURES}", flush=True)

    scaler = joblib.load(config.PROCESSED_DIR / "scaler.joblib")
    x_scaled = pd.read_csv(config.PROCESSED_DIR / "features_scaled.csv", index_col="paper_id",
                           dtype={"paper_id": str})
    y = x_scaled[model.TARGET]
    models_dir = config.PROCESSED_DIR / "models"

    baseline_forest = model.load_or_train("without_pagerank", x_scaled[cols], y, models_dir, scaler=scaler)
    subset_forest = feature_subsets.load_or_train_subset_model(
        x_scaled[cols], y, models_dir, scaler=scaler
    )

    # Validation check: base predictions from runs/base_scores.csv match direct scaled inference
    runs_base = pd.read_csv(experiment.RUNS_DIR / "base_scores.csv", index_col="paper_id",
                            dtype={"paper_id": str})
    rebuilt_base = feature_subsets.base_from_cached(subset_forest, runs_base, scaler)
    direct_base = experiment.to_pagerank_units(
        model.predict_scores(subset_forest, x_scaled.loc[runs_base.index]), scaler
    )
    gap = float(np.max(np.abs(rebuilt_base.to_numpy() - direct_base.to_numpy())))
    assert gap < 1e-12, f"base mf=2 reconstruction differs from direct inference by {gap}"
    print(f"hyperparameter & base inference checks passed (max |diff| = {gap:.2e})", flush=True)

    result = fsa.evaluate_run(scaler, x_scaled, baseline_forest, subset_forest)
    out = fsa.write_outputs(result)
    print(f"written to {out}", flush=True)


def overview():
    import pandas as pd

    from src import feature_subsets, fidelity, mean_aggregation, model

    rows = []
    imp_rows = []
    for dataset, feature_set in CONFIGS:
        run = "" if (dataset, feature_set) == ("pubmed", "full") else (
            dataset + ("" if feature_set == "full" else "_" + feature_set))
        folder = ROOT / "results" / run / "extensions" / "feature_subsets"
        if not (folder / "summary.csv").exists():
            print(f"skip {dataset}/{feature_set}: no outputs")
            continue

        summary = pd.read_csv(folder / "summary.csv")
        baseline = pd.read_csv(folder / "baseline_summary.csv").set_index("method")
        holdout = pd.read_csv(folder / "holdout_metrics.csv").set_index("method")
        paired = pd.read_csv(folder / "paired_differences.csv")
        imp = pd.read_csv(folder / "feature_importance.csv")
        imp.insert(0, "feature_set", feature_set)
        imp.insert(0, "dataset", dataset)
        imp_rows.append(imp)

        for method in (model.PRIMARY_MODEL, feature_subsets.METHOD, mean_aggregation.METHOD, fidelity.REFERENCE_METHOD):
            grp = summary[summary["method"] == method]
            if grp.empty:
                continue
            b = baseline.loc[method]
            rows.append({
                "dataset": dataset,
                "feature_set": feature_set,
                "method": method,
                "settings": len(grp),
                "holdout_r2": float(holdout.loc[method, "holdout_r2"]) if method in holdout.index else float("nan"),
                "holdout_spearman": float(holdout.loc[method, "holdout_spearman"]) if method in holdout.index else float("nan"),
                "baseline_fidelity": float(b["baseline_fidelity"]),
                "spearman_mean_over_settings": float(grp["spearman_mean"].mean()),
                "kendall_mean_over_settings": float(grp["kendall_mean"].mean()),
                "top10pct_kept_mean_over_settings": float(grp["top10pct_kept_mean"].mean()),
                "fidelity_mean_over_settings": float(grp["fidelity_mean"].mean()),
                "resolution_mean_over_settings": float(grp["resolution_mean"].mean()),
            })

        sub = paired[(paired["a"] == feature_subsets.METHOD) & (paired["b"] == model.PRIMARY_MODEL)]
        for metric, grp in sub.groupby("metric", sort=False):
            rows.append({
                "dataset": dataset,
                "feature_set": feature_set,
                "method": f"{feature_subsets.METHOD} - {model.PRIMARY_MODEL}",
                "settings": len(grp),
                "metric": metric,
                "mean_paired_diff_over_settings": float(grp["mean_diff"].mean()),
                "settings_where_mf2_higher": int((grp["mean_diff"] > 0).sum()),
                "run_wins_total": int(grp["wins"].sum()),
                "run_losses_total": int(grp["losses"].sum()),
            })

    out = ROOT / "results" / "extensions"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "feature_subsets_overview.csv", index=False)
    if imp_rows:
        pd.concat(imp_rows, ignore_index=True).to_csv(out / "feature_importance_overview.csv", index=False)
    print(f"overviews written to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="run all six configurations, then the overviews")
    parser.add_argument("--overview", action="store_true", help="only rebuild the cross-configuration overviews")
    args = parser.parse_args()
    if args.overview:
        overview()
    elif args.all:
        for dataset, feature_set in CONFIGS:
            env = dict(os.environ, CITATION_DATASET=dataset, FEATURE_SET=feature_set)
            subprocess.run([sys.executable, __file__], env=env, check=True, cwd=ROOT)
        overview()
    else:
        run_one()


if __name__ == "__main__":
    main()
