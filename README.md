# Stability and Structural Validity of Learned Node Importance in Citation Networks

Braude College of Engineering - Final Project, Phase B.
Question: does a Random Forest that combines several centrality measures give node rankings that are more stable under edge noise than any single measure? The no-PageRank forest is the primary scientific model; the forest that also receives its PageRank target is retained only as a direct-leakage control.

## Layout
- `data/raw/` original PubMed-Diabetes files, `data/processed/` cleaned graph
- `src/` the code, `notebooks/` one notebook per step, `tests/` pytest
- `docs/` paper (Phase A), plan, project log, decisions, cleaning report

## Quick start

Python 3.12.x (64-bit) is the supported local version. In Windows Git Bash:

```
python --version
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -m "not slow" -q
python -m pytest -q
```

The first test command verifies the code without the real-data/app tests. Run the
complete command after it passes; on a fresh clone, the real-data tests may build
the ignored model artifacts because they are not stored in Git.
Then open the notebooks in order (also works in Google Colab: the first cell clones the repo).

## Other datasets, the closeness test and the results report
The pipeline also runs on Cora and CiteSeer (`data/raw/cora`, `data/raw/citeseer`) and without the closeness feature:

```
CITATION_DATASET=cora FEATURE_SET=no_closeness python scripts/run_pipeline.py
python scripts/build_report.py
```

`CITATION_DATASET` is `pubmed`, `cora` or `citeseer`; `FEATURE_SET` is `full` or `no_closeness`. Each run writes to its own folder under `data/processed/` and `results/`. The results of all runs are compared in `results/report/results_report.pdf` (HTML next to it).

## Status
See `docs/project_log.md`. Done: step 1 (cleaning), step 2 (decomposition), step 3 (features + frozen scaler), step 4 (Random Forest), step 5 (base ranking), step 6 (perturbation engine), step 7 (scores on 270 perturbed graphs), step 8 (stability metrics), step 9 (network core + hypotheses). Results: `docs/results_summary.md`. Step 10 (tests + profiling): `docs/testing_and_performance.md`. Demo: `notebooks/09_demo.ipynb`, app: `streamlit run app/app.py`. Guides: `docs/user_guide.md`, `docs/maintainer_guide.md`. Before sharing: `docs/review_before_sharing.md`. Poster: `poster/poster.pdf` (A0).

The app can download the complete current dashboard as one self-contained HTML report. It includes the displayed charts, paper lookup, experiment results and methodology, and can be uploaded to Google Drive or printed to PDF.

## Phase B Extensions & Final Report
Additional Phase B analyses extend the framework across all six dataset/feature configurations (`pubmed`, `cora`, `citeseer` × `full`, `no_closeness`), writing outputs under `results/<run>/extensions/` and aggregated overviews under `results/extensions/`:
- **Mean aggregation** (`scripts/run_mean_aggregation.py`): non-learned equal-weight predictor baseline evaluated against the Primary Random Forest and PageRank.
- **PageRank fidelity & ranking resolution** (`scripts/run_fidelity.py`): tie-aware Spearman fidelity to original PageRank, score resolution/tie diagnostics, and stability–fidelity visualizations.
- **Feature subsets & permutation importance** (`scripts/run_feature_subsets.py`): `max_features=2` candidate-feature subsampling variant and held-out permutation importance for testing H2.
- **Final Phase B book**: `docs/PhaseB_Book_Final_18_12.docx`.
