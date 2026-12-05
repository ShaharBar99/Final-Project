"""Phase B, Proposal 3 - evaluate PageRank fidelity and ranking resolution from cached runs.

    python scripts/run_fidelity.py                 # active run (env vars, like run_pipeline.py)
    CITATION_DATASET=cora FEATURE_SET=no_closeness python scripts/run_fidelity.py
    python scripts/run_fidelity.py --all           # all six configurations + overview table

Needs results/<run>/runs/ (built by scripts/run_pipeline.py; not on GitHub) and the
frozen scaler data/processed/<run>/scaler.joblib. No centrality is recomputed and no
model is (re)trained. Existing caches and tables are only read.

Writes results/<run>/extensions/fidelity/ and, with --all,
results/extensions/fidelity_overview.csv.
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

    from src import config, fidelity_analysis as fa

    print(f"dataset={config.DATASET} feature_set={config.FEATURE_SET}", flush=True)
    scaler = joblib.load(config.PROCESSED_DIR / "scaler.joblib")
    result = fa.evaluate_run(scaler)
    out = fa.write_outputs(result)
    print(f"PageRank fidelity/stability identity verified; written to {out}")


def overview():
    import pandas as pd

    from src import fidelity, mean_aggregation, model

    rows = []
    for dataset, feature_set in CONFIGS:
        run = "" if (dataset, feature_set) == ("pubmed", "full") else (
            dataset + ("" if feature_set == "full" else "_" + feature_set))
        folder = ROOT / "results" / run / "extensions" / "fidelity"
        if not (folder / "fidelity_summary.csv").exists():
            print(f"skip {dataset}/{feature_set}: no outputs")
            continue
        summary = pd.read_csv(folder / "fidelity_summary.csv")
        baseline = pd.read_csv(folder / "baseline_fidelity_resolution.csv").set_index("method")
        paired = pd.read_csv(folder / "paired_fidelity_differences.csv")

        for method, grp in summary.groupby("method", sort=False):
            b = baseline.loc[method]
            rows.append({
                "dataset": dataset,
                "feature_set": feature_set,
                "method": method,
                "settings": len(grp),
                "baseline_fidelity": float(b["baseline_fidelity"]),
                "baseline_unique_count": int(b["unique_count"]),
                "baseline_resolution": float(b["resolution"]),
                "baseline_tie_fraction": float(b["tie_fraction"]),
                "baseline_largest_tie_fraction": float(b["largest_tie_fraction"]),
                "stability_mean_over_settings": float(grp["stability_mean"].mean()),
                "fidelity_mean_over_settings": float(grp["fidelity_mean"].mean()),
                "resolution_mean_over_settings": float(grp["resolution_mean"].mean()),
                "tie_fraction_mean_over_settings": float(grp["tie_fraction_mean"].mean()),
                "largest_tie_mean_over_settings": float(grp["largest_tie_fraction_mean"].mean()),
            })

        key_pairs = [
            (model.PRIMARY_MODEL, mean_aggregation.METHOD),
            (model.PRIMARY_MODEL, fidelity.REFERENCE_METHOD),
            (mean_aggregation.METHOD, fidelity.REFERENCE_METHOD),
        ]
        for a, b in key_pairs:
            sub = paired[(paired["a"] == a) & (paired["b"] == b)]
            for metric, grp in sub.groupby("metric", sort=False):
                rows.append({
                    "dataset": dataset,
                    "feature_set": feature_set,
                    "method": f"{a} - {b}",
                    "settings": len(grp),
                    "metric": metric,
                    "mean_paired_diff_over_settings": float(grp["mean_diff"].mean()),
                    "settings_where_a_higher": int((grp["mean_diff"] > 0).sum()),
                    "run_wins_total": int(grp["wins"].sum()),
                    "run_losses_total": int(grp["losses"].sum()),
                })

    out = ROOT / "results" / "extensions"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "fidelity_overview.csv", index=False)
    print(f"overview written to {out / 'fidelity_overview.csv'}")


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
