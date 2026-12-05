# Phase B Extension Summary: Mean Aggregation & PageRank Fidelity

**Branch:** `Proposals_MeanAggregation_Fidelty` (based on `niran`) · **Decisions:** D22, D23  
**Scope:** Proposals 1 (Non-learned Mean Aggregation) and 3 (Fidelity + Ranking Resolution) from Dr. Dvora Toledano-Kitai's feedback (30.11.26). Proposal 2 (`max_features=2` + permutation importance) is left for the next iteration.

---

## 1. Motivation (Our Research Perspective)

Our Phase A hypothesis asked whether combining multiple centrality measures with a Random Forest produces rankings that are more stable under structural perturbations than individual centralities. Across PubMed-Diabetes, Cora, and CiteSeer (9 perturbation settings × 30 repetitions), our earlier Phase B results did not support general superiority of the primary Random Forest (`rf_without_pagerank`).

Dr. Toledano-Kitai identified two immediate blind spots that we needed to resolve before drawing final conclusions:
1. **Does learning add value over simple combination?** Without a non-learned combination baseline, we could not tell whether combining centralities helps by itself or whether Random Forest regression adds (or hurts) robustness.
2. **Are "stable" methods actually preserving the target ranking?** Self-stability ($\rho$ against a method's *own* baseline) rewards any ranking that barely moves — including coarse, heavily tied metrics like k-core or degree — even if it disagrees strongly with PageRank, our target proxy for importance.

To answer both questions cleanly without disturbing our previously reported findings, we implemented **Mean Aggregation** (`src/mean_aggregation.py`, `src/mean_aggregation_analysis.py`) and **PageRank Fidelity + Ranking Resolution** (`src/fidelity.py`, `src/fidelity_analysis.py`) as versioned extensions writing to `results/<run>/extensions/`.

---

## 2. What Changed from the Proposal to the Implementation

The mathematical definitions match the research extension brief exactly, with six practical engineering refinements:

| Area | Proposal / Brief | Actual Implementation & Why |
|---|---|---|
| **Method storage** | Append new methods alongside existing ones; keep original artifacts intact. | Kept `experiment.METHODS` untouched (7 methods) and reconstructed `mean_aggregation` post-hoc from the cached raw centralities + frozen `scaler.joblib`, verified by SHA-256 scaler fingerprint. This preserved 100% of existing caches, metadata, and tables. |
| **Cache availability** | Assumed `results/<run>/runs/*.npz` might exist locally for cache-only post-processing. | Because `runs/` is git-ignored, we set up a pinned Python 3.12 `.venv` and regenerated all 6 configurations ($K=30$). Every regenerated stability/CV/core table matched the committed tables bit-for-bit before we restored untouched tracked files. |
| **Top-10% retention** | Requested per-repetition top-10% retention in extension outputs. | Existing `stability.py` only recorded fixed `top100_kept` and `top1000_kept`; we added `top10pct_kept` (`rank <= 0.10 * N`, matching `spearman_top10pct`) inside `mean_aggregation_analysis.py` without altering `stability.py`. |
| **Fidelity scope** | Listed 9 methods in full config (including Proposal 2's `max_features=2` RF). | Evaluates **8 methods** (`full`: 5 centralities + 2 RFs + `mean_aggregation`; `no_closeness`: 7 methods) because Proposal 2 is not yet implemented on this branch. |
| **Zero-range scaling** | Asked to confirm scaler zero-range behavior. | Followed `sklearn.preprocessing.MinMaxScaler` (zero range → scale 1, i.e. $x - \min$), matching exactly what the forests see, with explicit unit-test coverage. |
| **Visualizations** | Stability–fidelity scatter plots (one per setting or small multiples). | Generated a compact 3×3 small-multiples figure (`stability_fidelity.png`) per dataset/config with a $y=x$ PageRank diagonal and full `[0, 1.03]` x-axis so low-fidelity baselines (`betweenness`, `degree`) are never clipped. |

**Validation checks passed:** 97 unit/integration tests pass (`pytest -m "not slow"`), base mean reconstruction matches `features_scaled.csv` to $\le 9.1\times 10^{-14}$ on all 6 configs, cached perturbation reconstruction matches direct graph scoring to $\le 10^{-12}$, and PageRank satisfies $\text{Fid}_{\text{PR},0}=1.0$ and $\text{Fid}_{\text{PR},k}=\text{Stab}_{\text{PR},k}$ on every single repetition across all 1,620 runs.

---

## 3. Empirical Results (All 6 Configurations, Equal-Weighted Mean Over 9 Settings)

### 3.1 Stability vs. Fidelity Trade-off (`full` feature set)

| Dataset | Method | Base Fid. ($\text{Fid}_0$) | Perturbed Fidelity | Self-Stability | Top-10% Kept | Base Unique ($U$) | Perturbed Tie Frac. |
|---|---|---:|---:|---:|---:|---:|---:|
| **PubMed** ($N=19{,}717$) | `pagerank` | 1.000 | **0.793** | 0.793 | 0.565 | 7,967 | 0.573 |
| | `rf_without_pagerank` | 0.813 | **0.672** | 0.794 | 0.719 | 4,684 | 0.818 |
| | `mean_aggregation` | 0.379 | 0.363 | 0.859 | 0.812 | 4,954 | 0.662 |
| | `closeness` | 0.730 | 0.645 | 0.870 | 0.835 | 2,814 | 0.798 |
| | `degree` / `kcore` | 0.288 / 0.370 | 0.246 / 0.326 | **0.919 / 0.908** | **0.985 / 0.988** | 82 / 10 | **0.999 / 1.000** |
| **Cora** ($N=2{,}708$) | `pagerank` | 1.000 | **0.931** | 0.931 | 0.862 | 801 | 0.675 |
| | `rf_without_pagerank` | 0.986 | **0.908** | 0.921 | 0.799 | 996 | 0.669 |
| | `mean_aggregation` | 0.517 | 0.512 | 0.884 | 0.710 | 1,015 | 0.587 |
| | `closeness` | 0.976 | 0.901 | 0.923 | 0.815 | 358 | 0.839 |
| | `degree` / `kcore` | 0.477 / 0.267 | 0.459 / 0.263 | **0.941** / 0.878 | **0.870** / 0.815 | 37 / 4 | **0.995 / 1.000** |
| **CiteSeer** ($N=3{,}264$) | `pagerank` | 1.000 | **0.919** | 0.919 | 0.818 | 692 | 0.773 |
| | `rf_without_pagerank` | 0.963 | **0.886** | 0.915 | 0.776 | 677 | 0.800 |
| | `mean_aggregation` | 0.483 | 0.439 | 0.887 | 0.789 | 716 | 0.765 |
| | `closeness` | 0.941 | 0.868 | **0.923** | 0.848 | 208 | 0.932 |
| | `degree` / `kcore` | 0.355 / 0.226 | 0.334 / 0.217 | 0.922 / 0.885 | 0.909 / **0.986** | 31 / 7 | **0.997 / 1.000** |

### 3.2 Key Paired Comparisons (`rf_without_pagerank` vs. `mean_aggregation` and `pagerank`)

| Dataset (Config) | RF − Mean (Stability) | RF > Mean Settings | RF − Mean (Fidelity) | RF > Mean Settings | RF − PageRank (Fidelity) |
|---|---:|---:|---:|---:|---:|
| PubMed (`full`) | **−0.065** | 1/9 (26/270 runs) | **+0.309** | 9/9 (270/270 runs) | −0.121 (0/270) |
| Cora (`full`) | **+0.037** | 8/9 (239/270 runs) | **+0.396** | 9/9 (270/270 runs) | −0.023 (0/270) |
| CiteSeer (`full`) | **+0.028** | 9/9 (261/270 runs) | **+0.446** | 9/9 (270/270 runs) | −0.033 (0/270) |
| PubMed (`no_closeness`) | −0.067 | 0/9 (0/270 runs) | +0.143 | 9/9 (270/270 runs) | −0.362 (0/270) |
| Cora (`no_closeness`) | −0.075 | 0/9 (0/270 runs) | +0.112 | 9/9 (270/270 runs) | −0.408 (0/270) |
| CiteSeer (`no_closeness`) | −0.053 | 0/9 (0/270 runs) | +0.066 | 9/9 (270/270 runs) | −0.556 (0/270) |

---

## 4. Our Researcher Perspective & Key Takeaways

Adding Mean Aggregation, Fidelity, and Resolution fundamentally sharpened our interpretation of the project. If we had looked only at Mean Aggregation's self-stability, we might have concluded that on PubMed (and all three `no_closeness` runs) simple averaging beats Random Forest. **Fidelity completely changes that conclusion:**

1. **Learning adds massive target fidelity that equal-weight aggregation cannot achieve.**  
   Across every single one of the 1,620 perturbed graphs (6 configs × 270 runs), `rf_without_pagerank` beat `mean_aggregation` on PageRank fidelity **100% of the time** (+0.31 on PubMed, +0.40 on Cora, +0.45 on CiteSeer in `full`). Equal-weight averaging dilutes the strong PageRank signal (`closeness`) with low-fidelity structural measures (`degree`, `kcore`, `betweenness`), producing a ranking that is only weakly aligned with PageRank ($\text{Fid} \approx 0.36\text{–}0.51$). On Cora and CiteSeer (`full`), RF **dominates** mean aggregation on *both* axes (higher stability *and* vastly higher fidelity). On PubMed (`full`), there is a genuine trade-off: mean aggregation is more self-stable (+0.065), but only by abandoning the PageRank ranking (−0.309 fidelity).

2. **Resolution diagnostics expose why `degree` and `kcore` look artificially "unbeatable" on self-stability.**  
   On PubMed ($N=19{,}717$), `kcore` assigns only **10 distinct scores** (100% of nodes tied; 47% in the largest tie group) and `degree` assigns **82** (99.9% tied). Their ~0.91–0.92 self-stability and ~0.99 top-10% retention come with very low PageRank fidelity (0.22–0.46 across datasets). Meanwhile, `rf_without_pagerank` preserves fine-grained resolution (4,684 unique scores on PubMed, 996 on Cora, 677 on CiteSeer — comparable to PageRank itself) while maintaining 0.67–0.91 fidelity. This validates Dr. Toledano-Kitai's point: comparing self-stability across methods without fidelity and resolution conflates robustness with coarseness.

3. **No method beats PageRank itself on PageRank fidelity — and `closeness` is the hidden backbone.**  
   In 0/270 runs per configuration did `rf_without_pagerank` surpass `pagerank` on fidelity to original PageRank. Even under 20% perturbation, recomputing PageRank on the damaged graph tracks the original PageRank better than predicting it with our current RF. Furthermore, removing `closeness` (`no_closeness`) collapses RF's fidelity (−0.24 to −0.52) and makes RF *less* self-stable than `mean_aggregation` in 0/270 runs on every dataset. Notice also that in `full`, `closeness` alone sits remarkably close to `rf_without_pagerank` on the stability–fidelity plane (often slightly *higher* self-stability and only 0.01–0.03 lower fidelity).

4. **What this means for our thesis and next step (Proposal 2).**  
   Our honest, scientifically grounded story is much stronger now than a simple "RF didn't win":
   - Simple combination (`mean_aggregation`) does **not** preserve PageRank-like importance; supervised learning (`rf_without_pagerank`) is essential for fidelity.
   - Apparent "winners" on raw self-stability (`kcore`, `degree`, `mean_aggregation`) either have coarse resolution or low target fidelity.
   - However, because our current RF uses `max_features=1.0`, it leans overwhelmingly on `closeness` (47%–94% feature importance), which explains why it behaves so similarly to `closeness` and why we haven't yet tested the **feature-randomness compensation mechanism** hypothesized in Phase A (H2). Implementing **Proposal 2 (`max_features=2` + held-out permutation importance)** is therefore the exact next experiment needed to see whether forced feature diversity improves the stability–fidelity Pareto frontier.
