"""Phase B, Proposal 1 - evaluate non-learned mean aggregation from the cached experiment runs.

    python scripts/run_mean_aggregation.py                 # active run (env vars, like run_pipeline.py)
    CITATION_DATASET=cora FEATURE_SET=no_closeness python scripts/run_mean_aggregation.py
    python scripts/run_mean_aggregation.py --all           # all six configurations + overview table

Needs results/<run>/runs/ (built by scripts/run_pipeline.py; not on GitHub) and the
frozen scaler data/processed/<run>/scaler.joblib. No centrality is recomputed and no
model is (re)trained. Existing caches and tables are only read.

Writes results/<run>/extensions/mean_aggregation/ and, with --all,
results/extensions/mean_aggregation_overview.csv.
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

    from src import config, mean_aggregation, mean_aggregation_analysis as maa

    print(f"dataset={config.DATASET} feature_set={config.FEATURE_SET} "
          f"predictors={mean_aggregation.predictors()}", flush=True)
    scaler = joblib.load(config.PROCESSED_DIR / "scaler.joblib")
    result = maa.evaluate_run(scaler)

    # validation: the base mean rebuilt from natural-unit cached scores must equal the
    # mean computed directly from the saved scaled feature table of the original graph
    scaled = pd.read_csv(config.PROCESSED_DIR / "features_scaled.csv", index_col="paper_id",
                         dtype={"paper_id": str})
    direct = scaled.loc[result["base_mean"].index, mean_aggregation.predictors()].mean(axis=1)
    gap = float(np.max(np.abs(direct.to_numpy() - result["base_mean"].iloc[:, 0].to_numpy())))
    assert gap < 1e-12, f"base mean reconstruction differs from features_scaled.csv by {gap}"
    print(f"base reconstruction check passed (max |diff| = {gap:.2e})")

    out = maa.write_outputs(result)
    print(f"written to {out}")


def overview():
    import pandas as pd

    from src import mean_aggregation, model

    rows = []
    for dataset, feature_set in CONFIGS:
        run = "" if (dataset, feature_set) == ("pubmed", "full") else (
            dataset + ("" if feature_set == "full" else "_" + feature_set))
        folder = ROOT / "results" / run / "extensions" / "mean_aggregation"
        if not (folder / "ranking_stability.csv").exists():
            print(f"skip {dataset}/{feature_set}: no outputs")
            continue
        summary = pd.read_csv(folder / "ranking_stability.csv")
        paired = pd.read_csv(folder / "paired_differences.csv")
        for method, grp in summary.groupby("method", sort=False):
            rows.append({"dataset": dataset, "feature_set": feature_set, "method": method,
                         "settings": len(grp),
                         "spearman_mean_over_settings": grp["spearman_mean"].mean(),
                         "kendall_mean_over_settings": grp["kendall_mean"].mean(),
                         "top10pct_kept_mean_over_settings": grp["top10pct_kept_mean"].mean()})
        rf = paired[(paired["a"] == model.PRIMARY_MODEL) & (paired["b"] == mean_aggregation.METHOD)]
        for metric, grp in rf.groupby("metric", sort=False):
            rows.append({"dataset": dataset, "feature_set": feature_set,
                         "method": f"{model.PRIMARY_MODEL} - {mean_aggregation.METHOD}",
                         "settings": len(grp), "metric": metric,
                         "mean_paired_diff_over_settings": grp["mean_diff"].mean(),
                         "settings_where_rf_higher": int((grp["mean_diff"] > 0).sum()),
                         "run_wins_total": int(grp["wins"].sum()),
                         "run_losses_total": int(grp["losses"].sum())})
    out = ROOT / "results" / "extensions"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "mean_aggregation_overview.csv", index=False)
    print(f"overview written to {out / 'mean_aggregation_overview.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="run all six configurations, then the overview")
    parser.add_argument("--overview", action="store_true", help="only rebuild the cross-configuration overview")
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
