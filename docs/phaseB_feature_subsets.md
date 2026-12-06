# Phase B, Proposal 2: Random Feature Subsets (`max_features=2`) & Permutation Importance

**Branch:** `Proposals_MeanAggregation_Fidelty` (based on `niran`) · **Decision:** D24 in [decisions.md](decisions.md)  
**Scope:** Proposal 2 from Dr. Dvora Toledano-Kitai's feedback (30.11.26), completing the unified 9-method comparison (`full`; 8 methods in `no_closeness`).

---

## 1. Research Question

> **Does the feature-randomness mechanism hypothesized in Phase A (H2) actually improve robustness?**

The original primary model (`rf_without_pagerank`) used scikit-learn's default `max_features=1.0`, making all predictors eligible at every split. While bootstrap sampling still introduces randomness, a single dominant predictor (`closeness`: 47% impurity share on PubMed, 90% on Cora, 94% on CiteSeer) can be selected repeatedly at top splits. Thus, the random feature-subset mechanism described in Phase A H2 was not actually being tested.

## 2. Predefined Configuration & Methodology

* **Model (`rf_without_pagerank_mf2`):** Identical to `rf_without_pagerank` in every hyperparameter (`n_estimators=200`, `min_samples_leaf=5`, `bootstrap=True`, `random_state=42`) **except** `max_features=2` (programmatically verified by `feature_subsets.verify_only_max_features_differs`).
* **Feature-subset rule (fixed before execution, never tuned on perturbation results):**
  * `full`: 2 of 4 predictors (`degree`, `betweenness`, `closeness`, `kcore`).
  * `no_closeness`: 2 of 3 predictors (`degree`, `betweenness`, `kcore`), tracked as a separately identified reduced-feature configuration.
  * PageRank is never included as an input.
* **Frozen cache-only inference:** Fitted once on `data/processed/<run>/features_scaled.csv`, cached with SHA-256 metadata under `data/processed/<run>/models/rf_without_pagerank_mf2.joblib`, and evaluated on the existing cached natural-unit `.npz` perturbation arrays using the verified frozen scaler (`scaler.joblib`), single-threaded deterministic prediction, and conversion back to PageRank units. No centralities are recomputed and no original caches or tables are modified.
* **Held-out permutation importance:** Evaluated on the exact same 80/20 held-out split (`random_state=42`) as `model.holdout_check` for both `max_features=1.0` and `max_features=2`, using `scoring="r2"`, `n_repeats=30`, `random_state=42`, single-threaded (`n_jobs=1`). Reports mean and population SD of $R^2$ decrease alongside impurity-based importances. *(Caveat: correlated predictors can mask each other's permutation importance.)*

| File | Role |
|---|---|
| `src/feature_subsets.py` | Training, caching, hyperparameter check, cached inference, held-out permutation importance |
| `src/feature_subsets_analysis.py` | Unified 9-method stability/fidelity/resolution evaluation, paired differences, and plots |
| `scripts/run_feature_subsets.py` | CLI runner for one configuration or `--all` six + cross-configuration overviews |
| `tests/test_feature_subsets.py` | 5 validation tests (hyperparameter isolation, PageRank exclusion, cached vs direct $\le 10^{-12}$, determinism, plots) |

## 3. Outputs (`results/<run>/extensions/feature_subsets/`)

* `holdout_metrics.csv` — Held-out $R^2$ and Spearman for `max_features=1.0` vs. `max_features=2`.
* `feature_importance.csv` — Impurity importance (full & holdout) + held-out permutation importance (mean, SD) per feature.
* `baseline_summary.csv`, `per_run_metrics.csv`, `summary.csv`, `cv_summary.csv` — Full 9-method (8 in `no_closeness`) stability, top-10% retention, PageRank fidelity, resolution/tie diagnostics, and CV.
* `paired_differences.csv` — Descriptive paired per-run differences `a - b` (including `rf_without_pagerank_mf2 - rf_without_pagerank`, wins/ties/losses).
* `stability_fidelity_9methods.png` & `feature_importance_comparison.png` — Measured 3×3 stability–fidelity scatter plots and feature-importance bar charts.
* Cross-configuration overviews: `results/extensions/feature_subsets_overview.csv` and `results/extensions/feature_importance_overview.csv`.

---

## 4. Empirical Results (`rf_without_pagerank_mf2` vs. `rf_without_pagerank`)

### 4.1 Paired Perturbation Performance (Equal-Weighted Mean Across 9 Settings, $K=30$)

| Dataset (Config) | Holdout $R^2$ (`1.0 → 2`) | Δ Global Spearman (`mf2 − mf1`) | Settings `mf2 > mf1` | Δ Top-10% Kept (`mf2 − mf1`) | Settings `mf2 > mf1` | Δ Fidelity (`mf2 − mf1`) | Settings `mf2 > mf1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PubMed (`full`)** | `0.747 → 0.746` | **+0.0138** | **8/9** (238/270) | **+0.0226** | **9/9** (253/270) | **+0.0011** | 5/9 (150/270) |
| **Cora (`full`)** | `0.673 → 0.721` | **−0.0295** | 0/9 (0/270) | −0.0097 | 5/9 (139/270) | **−0.0476** | 0/9 (0/270) |
| **CiteSeer (`full`)** | `0.835 → 0.786` | **−0.0090** | 0/9 (0/270) | +0.0050 | 7/9 (169/270) | **−0.0274** | 0/9 (0/270) |
| PubMed (`no_closeness`) | `0.259 → 0.263` | −0.0028 | 3/9 (90/270) | **+0.0203** | **9/9** (265/270) | −0.0021 | 3/9 (74/270) |
| Cora (`no_closeness`) | `0.282 → 0.396` | **+0.0113** | **9/9** (268/270) | −0.0102 | 5/9 (129/270) | −0.0032 | 0/9 (37/270) |
| CiteSeer (`no_closeness`) | `0.450 → 0.420` | **+0.0097** | **9/9** (268/270) | −0.0180 | 6/9 (138/270) | +0.0034 | 8/9 (232/270) |

### 4.2 Feature Importance Shift (`full` Config: Impurity Share & Held-Out Permutation $R^2$ Drop)

| Dataset | Feature | Impurity (`mf=1.0 → mf=2`) | Permutation $R^2$ Drop (`mf=1.0`) | Permutation $R^2$ Drop (`mf=2`) |
|---|---|---:|---:|---:|
| **PubMed** | `closeness` | `0.466 → 0.476` | `1.120 ± 0.062` | `1.010 ± 0.046` |
| | `degree` | `0.436 → 0.358` | `1.121 ± 0.055` | `0.717 ± 0.025` |
| | `kcore` | `0.053 → 0.121` | `0.639 ± 0.019` | `0.391 ± 0.013` |
| | `betweenness` | `0.045 → 0.044` | `0.225 ± 0.007` | `0.146 ± 0.006` |
| **Cora** | `closeness` | `0.898 → 0.607` | `1.883 ± 0.095` | `1.144 ± 0.060` |
| | `degree` | `0.090 → 0.291` | `0.033 ± 0.022` | `0.239 ± 0.029` |
| | `betweenness` | `0.009 → 0.096` | `0.011 ± 0.008` | `0.036 ± 0.013` |
| | `kcore` | `0.003 → 0.006` | `0.007 ± 0.001` | `0.000 ± 0.002` |
| **CiteSeer** | `closeness` | `0.939 → 0.711` | `1.531 ± 0.051` | `1.080 ± 0.041` |
| | `degree` | `0.014 → 0.213` | `0.014 ± 0.001` | `0.117 ± 0.012` |
| | `betweenness` | `0.018 → 0.047` | `0.000 ± 0.004` | `0.007 ± 0.007` |
| | `kcore` | `0.029 → 0.028` | `0.089 ± 0.006` | `0.068 ± 0.006` |

---

## 5. Researcher Interpretation (What This Tells Us About H2)

1. **H2's feature-randomness mechanism works — conditionally, when multiple predictors carry genuine signal.**  
   On **PubMed (`full`)**, held-out permutation importance reveals that *three* predictors (`closeness`, `degree`, `kcore`) all carry substantial predictive signal (note how `kcore` had only 5.3% impurity share yet a massive `0.639` permutation $R^2$ drop!). Restricting splits to `max_features=2` spreads weight more evenly (`kcore` rises to 12.1%) and **improves stability at equal fidelity**: global Spearman rises `+0.0138` (8/9 settings), top-10% retention rises `+0.0226` (9/9 settings, 253/270 runs), and PageRank fidelity is unchanged (`+0.0011`).
2. **When a single feature dominates true predictive signal, forcing feature randomness hurts.**  
   On **Cora (`full`)** and **CiteSeer (`full`)**, held-out permutation importance confirms that `closeness` is overwhelmingly the only strong predictor of PageRank (`1.88` vs. `0.03` on Cora; `1.53` vs. `0.01` on CiteSeer). Restricting `max_features=2` forces trees to split on weaker proxies (`degree`, `betweenness`) whenever `closeness` is excluded from the 2-feature draw, reducing *both* global stability (`−0.030` Cora, `−0.009` CiteSeer, 0/9 settings) and PageRank fidelity (`−0.048` Cora, `−0.027` CiteSeer, 0/9 settings).
3. **Validation checks passed:** All 6 configurations passed `verify_only_max_features_differs`, exact base inference reproduction (`max |diff| = 0.00e+00`), and the PageRank fidelity/stability identity.
