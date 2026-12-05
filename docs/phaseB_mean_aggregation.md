# Phase B, Proposal 1: non-learned mean aggregation

Branch: `Proposals_MeanAggregation_Fidelty` (based on `niran`). Decision D22 in [decisions.md](decisions.md).
Fidelity (Proposal 3) is planned for the same branch and is **not** part of this step.

## Question
Does combining centralities help by itself, or does the learned Random Forest add value?
This is a new **score per node**, computed inside every graph before evaluation. It is
different from the existing "mean correlation", which averages results across perturbations.

## Definition

    SCORE_mean(v) = (1 / |F|) * sum_{j in F} c~_j(v)

* `F` = the predictors of the primary model `rf_without_pagerank`
  (`degree, betweenness, closeness, kcore`; `|F| = 3` with `FEATURE_SET=no_closeness`).
  PageRank is never included.
* `c~_j` = centrality `j` transformed with the **original frozen scaler**
  (`data/processed/<run>/scaler.joblib`). Not clipped, not refitted, exactly like the forest inputs.
* Zero-range columns follow sklearn (range replaced by 1, i.e. `x - min`), as the forest sees them.
* The score is dimensionless (mean of scaled centralities). It is not converted to PageRank units.
  CV depends on shifts, so compare the CV of this method mainly with itself. Use the rank-based
  metrics to compare methods.

## How it is computed (no recomputation, no retraining)
The cached arrays `results/<run>/runs/<kind>_<level>.npz` already store the five single
centralities in natural units (D12). `src/mean_aggregation.py` takes those columns **by name**,
applies the frozen scaler and averages `F`. Before any use, the script checks that the scaler's
fingerprint matches the one recorded in every cache's metadata. The original
`experiment.METHODS`, the caches and the tables are only read, never changed.

| File | Role |
|---|---|
| `src/mean_aggregation.py` | the score: `mean_from_raw`, `score_graph` (direct path), `mean_from_cached`, `base_from_cached` |
| `src/mean_aggregation_analysis.py` | adds the method to each setting, runs `stability.evaluate_setting`, summaries, paired differences |
| `scripts/run_mean_aggregation.py` | runs one configuration (env vars as in `run_pipeline.py`) or `--all` six + overview |
| `tests/test_mean_aggregation.py` | validation checks (below) |

## Run

    # once per configuration, builds the (git-ignored) caches; skips valid caches
    CITATION_DATASET=cora FEATURE_SET=full python scripts/run_pipeline.py
    # mean aggregation for all six configurations + overview
    python scripts/run_mean_aggregation.py --all

## Outputs: `results/<run>/extensions/mean_aggregation/`
| File | Content |
|---|---|
| `per_run_metrics.csv` | per kind, level, method (7 original + `mean_aggregation`), run: Spearman, Kendall tau-b, Spearman over top 10 %, **top-10 % retention**, top-100/1000 retention |
| `ranking_stability.csv` | mean, population SD and number of valid runs (`_n`) of every metric. Undefined correlations stay NaN and are not counted |
| `paired_differences.csv` | per-run differences `a - b` on the same perturbed graph: `rf_without_pagerank - mean`, `rf_with_pagerank - mean`, `mean - <each centrality>`; mean, SD, n, wins/ties/losses |
| `cv_summary.csv` | node-level CV summary, including the new method |
| `base_mean_scores.csv` | the mean score on the original graph |
| `provenance.json` | predictors, definition, version, SHA-256 of every source `.npz`, library versions |

`results/extensions/mean_aggregation_overview.csv` averages the nine settings per configuration
and counts in how many settings and runs the primary RF beats the mean.

These are descriptive paired comparisons, not significance tests. They are a supplementary analysis
and are not preregistered success criteria.

## Validation checks
* The predictors are exactly the primary-model inputs, without PageRank (test).
* Hand-calculated values, no clipping and the zero-range convention (tests).
* The mean rebuilt from cached arrays equals the direct calculation on freshly perturbed graphs
  (same seeds, same node order) to within 1e-12 on a synthetic fixture (test).
* The base mean from `runs/base_scores.csv` equals the mean of `features_scaled.csv` (checked by the script on every run).
* Appending the method leaves every original score and metric unchanged (tests).
* Regenerating the caches with `run_pipeline.py` reproduced all committed tables. Only the timing
  column of `out_of_range.csv` and the binary pickle of `scaler.joblib` differ.

## Reading the result (conditional on fidelity, Proposal 3)
| Outcome | Interpretation |
|---|---|
| RF more stable than mean | the learned mapping adds robustness. This does not prove feature compensation |
| Similar | learning shows no extra stability. This does not prove the mechanisms are the same |
| Mean more stable | learning may add sensitivity compared with equal weights |
| Both below single baselines | in that setting, combining shows no robustness advantage |
