# 3WNCROD Thesis Research Repository

This repository contains the experimental code, benchmark datasets, and evaluation pipeline for thesis research on **3WNCROD** (Three-Way Neighborhood Characteristic Region-based Outlier Detection) and its extensions across 30 benchmark subsets from 10 numerical, categorical, and mixed datasets. The 10 dataset families are Annthyroid, CreditA, German, Heart, Lymphography, Mammography, Mushroom, Musk, Thyroid, and WDBC, with three subsets per family (`A1`–`A3`, `C1`–`C3`, ..., `W1`–`W3`).

---

## Project goal

The main objective is to reproduce, accelerate, and extend the 3WNCROD anomaly-detection method. The repository currently covers:

- baseline paper reproduction (`1_reproduction`)
- runtime-optimized scoring (`2_Running Time Optimised`)
- greedy coordinate-ascent feature-wise $\lambda$ search (`3_FeatureWise`, `4_FeatureWise2`, `5_FeatureWise3`)
- joint and hybrid $\lambda$ optimization via Optuna TPE and memetic DE / CMA-ES with coordinate polishing (`6_Optimization1`, `8_Optimization3`)
- robust neighborhood-radius scale estimators and type-aware distance variants that replace or complement the sensitive baseline: Winsorized std, safe MAD, inflation-gated MAD / Winsorized scales, log-shrinkage blending, ratio-capped gated MAD, asymmetric upper-tail Winsorization / Huber M-scale, and Gower-style type-aware distance (`9_Robust Radius1` through `16_Robust Radius8`)
- exploratory data analysis (`EDA/`), Friedman/Nemenyi statistical comparison against the paper baselines (`result/20_Important test/`), and design reports for further extensions (`Idea's/`)
- unified dataset loading, metric evaluation, and comparison against paper-reported baselines

---

## Repository layout

| Path | Contents |
|---|---|
| `baseline/` | Reference materials: original MATLAB/Python code (`baseline/Code/`), benchmark datasets (`baseline/datasets/`), and the paper with its Markdown copy (`baseline/papers/`). |
| `data_loaders/` | Subset registry and loading utilities: `criteria.py` (subset metadata and selection rules), `loader.py` (`load_subset`), `base.py` (CSV/MAT readers and numeric-feature normalization). |
| `evaluators/` | Scoring logic: `metrics.py` computes ROC-AUC and Average Precision (AP) and extracts detected/missed outliers by Top-K ranking. |
| `implementations/` | Runnable experiment scripts and the vectorized 3WNCROD kernels. See the catalog below. |
| `result/` | Generated outputs of every experiment: performance and timing tables, sweep logs, configuration snapshots, scale diagnostics, charts, and statistical-test artifacts. |
| `EDA/` | Reproducible exploratory data analysis for all 30 subsets / 10 families. See `EDA/README.md`. |
| `Idea's/` | Research notes and design/evaluation reports (written in Persian) documenting the feature-wise, metaheuristic, robust-radius, and subspace-outlier ideas. |
| `main.py`, `_cost.py` | Legacy experiment helpers. `main.py` still points to older `baseline/reproduction/` and `New_idea/` paths that are not part of the current tree; `_cost.py` is a one-off cost-estimation script. The current entry points are the per-implementation scripts listed below. |
| `.agents/`, `.claude/` | Coding-assistant skill definitions used during development; not part of the benchmark pipeline. |

---

## Getting started

The experiments are plain Python scripts. Run them from the repository root.

```powershell
# Dependencies (the recorded runs used Python 3.13; a project-local .venv is present)
pip install numpy pandas scipy scikit-learn matplotlib optuna pymoo

# Example: reproduce the paper benchmark (global lambda sweep, all 30 subsets)
python "implementations/1_reproduction/run_reproduction.py"

# Example: feature-wise lambda search over all subsets
python "implementations/3_FeatureWise/Run_featurewise.py" ALL

# Example: one robust-radius variant over all subsets
python "implementations/11_Robust Radius3/Run_adaptive_radius.py" --subsets ALL

# Example: the R5 shrinkage variant (same runner as R3, different gate mode)
python "implementations/11_Robust Radius3/Run_adaptive_radius.py" --gate-mode shrinkage --output-dir "result/13_Robust Radius5"

# Reproduce the Friedman/Nemenyi analysis (writes into result/20_Important test/)
python "result/20_Important test/run_friedman_nemenyi.py"

# Reproduce the EDA artifacts
py -3.13 EDA/run_eda.py
```

Notes:

- The datasets are read from `baseline/datasets/`; do not move them.
- Each runner writes to its matching numeric `result/...` directory (created automatically). Robust-radius runners accept `--subsets`, `--output-dir`, and `--no-charts`; see each script's `--help` for the complete options.
- Some implementation docstrings still mention older folder names (for example `result/4_Running Time Optimised` or `result/3.1_FeatureWise1.1`). The canonical output folders are the ones listed in this README and match the path constants in the current runners.

---

## Implementations

All experiments use the same 30 subsets, the shared `data_loaders` and `evaluators` modules, and the AP / ROC-AUC metrics.

### Global-$\lambda$ baselines

1. `implementations/1_reproduction`
   - Reimplements the paper's original global-$\lambda$ experiment. It evaluates 20 values (`0.1`–`2.0`, step `0.1`) for each of the 30 subsets, selects the best $\lambda$ independently for AP and ROC-AUC, and saves comparison tables, `lambda_roc_curves.csv`, and sensitivity plots (`Charts/Fig4_*`).

2. `implementations/2_Running Time Optimised`
   - A vectorized, computationally optimized implementation of the same scoring method and global-$\lambda$ sweep, with identical recorded scores and workload. It produces the same tables and family-level AP/ROC-vs-$\lambda$ charts (`charts/`).

### Feature-wise $\lambda$ ($\lambda_j$ per attribute)

3. `implementations/3_FeatureWise`
   - Replaces the shared $\lambda$ with a separate $\lambda_j$ for each active, non-constant numerical feature ($\delta_j = \widehat{\sigma}_j / \lambda_j$). Greedy coordinate ascent tests the `0.1`–`3.0` grid (step `0.1`), starts from all ones, and holds other coordinates fixed. AP and ROC-AUC are optimized separately, with early stopping at a perfect score (`1.0`). It also exports detected/missed outlier tables.

4. `implementations/4_FeatureWise2`
   - Repeats coordinate-ascent passes, initializing each pass from the best vector found in the previous one. It stops at a perfect score, stagnation, or the configured pass limit, and saves pass-specific results (Pass 1–Pass 5 recorded).

5. `implementations/5_FeatureWise3`
   - A stricter multi-pass search variant with convergence checks across passes, perfect-score stopping, and cumulative runtime reporting (Pass 1–Pass 4 recorded).

### Joint and hybrid $\lambda$ optimization

6. `implementations/6_Optimization1`
   - Jointly searches active feature $\lambda_j$ values with Optuna's TPE sampler, so candidate vectors can account for interactions between features. The search uses `[0.1, 3.0]` at step `0.1`, starts with the all-ones vector, and stops when the target metric reaches `1.0`. Saved result groups cover 100, 200, and 400 trials for AP and ROC-AUC (seed `42`).

8. `implementations/8_Optimization3`
   - A two-stage hybrid (memetic) search: DE or CMA-ES explores the continuous `[0.1, 3.0]` space, then the best candidate is snapped to the `0.1` grid and refined with greedy coordinate ascent. The default configuration is 300 global evaluations and up to two polishing passes per metric. Relevant CLI options: `--global-algo {DE,CMAES}`, `--global-evals`, `--polish-passes`, `--seed`.

> Folder number `7` (an Optimization2 / CMA-ES-only benchmark) is not present in the current tree; the optimization results reported here are the Optuna TPE runs in `6_Optimization1` and the hybrid runs in `8_Optimization3`.

### Robust neighborhood-radius scales

In 3WNCROD, every numerical attribute $j$ gets the neighborhood radius $\delta_j = \widehat{\sigma}_j / \lambda_j$, where $\widehat{\sigma}_j$ is estimated on the selected subset. The baseline uses the population standard deviation (`ddof=0`) of the whole column. Experiments 9–14 keep the same algorithm, hyperparameters, and global-$\lambda$ sweep (`0.1`–`2.0`, step `0.1`, independent AP/ROC selection, early stop at `1.0`) and only replace $\widehat{\sigma}_j$. As in the baseline, a column is treated as numerical exactly when all its values are $\le 1$ (nominal attributes get $\epsilon = 0$).

9. `implementations/9_Robust Radius1` — **Winsorized std**
   - Clips each numerical column to its `[alpha, 1-alpha]` quantile interval (`alpha = 0.05`, linear interpolation) and uses the population std of the clipped values. If that scale is exactly zero, the current code falls back to the column median. Two output directories are recorded: `result/9_Robust Radius1(std)` and `result/9_Robust Radius1.1(median)`; their scores are identical because no active non-constant numerical feature triggered the fallback. The current runner's default output directory is the `(median)` one.

10. `implementations/10_Robust Radius2` — **Safe-MAD**
    - Robust scale chosen per numerical column in this order: `1.4826 * MAD` → `0.7413 * IQR` → population std of the $\alpha$-Winsorized column → `0`. There is deliberately no fallback to the ordinary standard deviation.

11. `implementations/11_Robust Radius3` — **Inflation-gated adaptive scale**
    - Computes the ordinary std and the safe-MAD scale for each numerical feature, and the inflation ratio $r_j = \text{std}_j / \text{robust}_j$. In the default `gated` mode ($\tau = 3.0$), the robust scale replaces std only when $r_j > \tau$; otherwise std is kept. The same runner also supports `--gate-mode shrinkage`: a log-blended scale $(1-w_j)\,\text{std}_j + w_j\,\text{robust}_j$ with $w_j = \mathrm{clip}(\log r_j / \log \tau, 0, 1)$.

12. `implementations/12_Robust Radius4` — **Inflation-gated Winsorized scale**
    - Same gating idea, but the replacement for gated features is the Winsorized std (`alpha = 0.05`) rather than MAD. The default mode is `gated_winsor`; `winsor_shrinkage` and `mad_shrinkage` blend modes are also implemented.

13. `implementations/13_Robust Radius5` — **Shrinkage-gated scale**
    - No new algorithm code: `script.py` records the exact command that runs the `11_Robust Radius3` runner with `--gate-mode shrinkage` and writes to `result/13_Robust Radius5`. This is the soft log-blended version of R3.

14. `implementations/14_Robust Radius6` — **Ratio-capped inflation-gated MAD**
    - Same gating as R3, but when $r_j > \tau$ the scale is capped by a floor: $\widehat{\sigma}_j = \max(\text{robust}_j,\ \text{std}_j / c_{\max})$ with $c_{\max} = 20$. This keeps the robust scale for moderately inflated features while preventing extreme deflation (for example the `~3930x` ratio seen on CreditA).
15. `implementations/15_Robust Radius7` — **Asymmetric upper-tail / Huber robust scale**
   - Supports `upper_tail_winsorized_std` (upper-tail clipping only, `alpha=0.05`) and `huber_mscale`. The recorded run in `result/15_Robust Radius7/upper_tail_winsorized_std` is the upper-tail Winsorized mode; Huber was implemented but not recorded in the current benchmark table.
16. `implementations/16_Robust Radius8` — **Type-aware Gower distance**
   - Keeps the original per-attribute neighbourhood radii, but computes the pairwise characteristic-region distance with range-normalized absolute differences for numerical attributes and exact-match dissimilarity for nominal attributes. The recorded run uses the global-$\lambda$ sweep and the thresholds $d_1=1/3$, $d_2=1/2$, and $d_3=0.9$ on the normalized Gower distance.

All robust-radius scripts include unit tests next to the runner (for R1, R2, R3, R4, R6, R7, and R8); R5 reuses R3's code.

---

## Idea's/ design reports

The `Idea's/` folder documents the research progression (in Persian):

- `1_featurewise_search_strategies.md` — candidate $\lambda$-vector search strategies (Bayesian optimization, DE, CMA-ES, cyclic coordinate ascent, hybrids, surrogate-assisted search).
- `2_metaheuristic_search_report.md` — comparison of metaheuristics for this small-dimensional search and the recommended hybrid protocol.
- `3_robust_radius_scale_analysis.md` — initial analysis of replacing std with robust scale estimators.
- `4.1_robust_radius_scale_evaluation.md` — quantitative feasibility of robust radii and exact formulas.
- `4.2_robust_radius_evaluation_and_roadmap.md` — empirical evaluation of R1 and R2.
- `4.3_robust_radius_3_evaluation_and_next_steps.md` — evaluation of R3 and the next directions.
- `4.4_robust_radius_master_reference.md` — master reference for R1–R4 and the roadmap (written before R5/R6 results were recorded).
- `5_3WNCROD_subspace_outlier_report.md` — design report on subspace-outlier detection; ideas are analyzed but **not implemented** in the current tree.

> `4.4` also discusses a `14_RR_Opt` experiment (R3 combined with the hybrid optimizer). That experimental implementation was later removed from the repository; in the current tree, folder `14_...` refers to `14_Robust Radius6`. Reports `4.1`–`4.4` predate the recorded R5 and R6 runs, so the CSVs in `result/` are authoritative for those two variants.

---

## EDA/ exploratory analysis

`EDA/README.md` describes a reproducible EDA pipeline covering all 30 subsets and 10 families with fixed seed `42`:

- main report `EDA/cross_dataset_report.md`; machine-readable `dataset_summary.csv` and `family_summary.csv`
- per-family and per-subset `report.md`, `summary.json`, `feature_profile.csv`, `outlier_summary.csv`, `correlation_spearman.csv`, `redundancy_pairs.csv`, and plots
- `idea_prioritization.md`, `methodology.md`, `VALIDATION.md`, and `run_manifest.json` (input hashes, versions, runtime)

Raw files in `baseline/datasets/` are only read; no preprocessing or outlier removal is applied to them. The EDA validation reports 30/30 subsets loaded with zero registry mismatches.

---

## Result artifacts

Everything generated by the runs lives under `result/`:

- `1_reproduction/` — `Table1_Performance_Comparison.csv`, `Table2_RunningTime_Comparison.csv`, `lambda_roc_curves.csv`, and `Charts/` with 8 `Fig4_*` ROC-AUC sensitivity panels. (`1/` is an archived earlier snapshot; see caveats.)
- `2_Running Time Optimised/` — performance/timing tables and `charts/` (family-level AP/ROC vs $\lambda$, 16 files). `1_Top/` and `2/` are archived earlier timing snapshots.
- `3_FeatureWise/` — performance and timing tables, `Outliers_Summary_*.csv`, and `outliers/` with per-subset detected/missed outlier lists for AP and ROC-AUC.
- `4_FeatureWise2/` — `Table1`/`Table2` per pass, Pass 1 through Pass 5.
- `5_FeatureWise3/` — `Table1`/`Table2` per pass, Pass 1 through Pass 4.
- `6_Optimization1/` — `trials_100/`, `trials_200/`, `trials_400/`, each with performance and timing tables.
- `8_Optimization3/` — performance and timing tables for the hybrid run.
- `9_Robust Radius1(std)/`, `9_Robust Radius1.1(median)/`, `10_Robust Radius2/`, `11_Robust Radius3/`, `12_Robust Radius4/`, `13_Robust Radius5/`, `14_Robust Radius6/`, `15_Robust Radius7/`, `16_Robust Radius8/` — performance and timing tables, lambda sweeps, configuration snapshots, diagnostics, and family-level charts. R7 stores the recorded upper-tail run under `upper_tail_winsorized_std/`; R8 stores `Distance_Diagnostics.csv` for its Gower/type-aware feature split.
- `20_Important test/` — Friedman/Nemenyi outputs: `Friedman_Nemenyi_Report.md`, summary/pairwise/average-rank CSVs, critical-difference diagrams (PNG/PDF, including the 14-method replacement sensitivity analysis), `Analysis_Manifest.json`, and the reproducible script `run_friedman_nemenyi.py`.

---

## Benchmark results: AP and ROC-AUC

### $\lambda$-search experiments

The table below reports the recorded Average Precision (AP) and ROC-AUC for all 30 benchmark subsets. Each result cell is formatted as `AP / ROC-AUC`; execution time, lambda vectors, and paper-reference values are omitted. The values are transcribed from the corresponding performance CSVs in `result/`. The reproduction and runtime-optimized runs have identical recorded scores but are shown separately because they are distinct implementations. The three `Optimization1` columns show the recorded Optuna TPE runs (`100`, `200`, and `400` trials, seed `42`, lambda step `0.1`), and `Optimization3 (Hybrid)` reports the 30-subset memetic DE + coordinate-polish run from `result/8_Optimization3/`.

`FeatureWise2 P5` and `FeatureWise3 P4` report the corresponding saved pass outputs; intermediate pass columns are omitted. The final row reports the average of the 30 per-subset values.

| Dataset | Reproduction | Optimized | FeatureWise | FeatureWise2 P5 | FeatureWise3 P4 | Optimization1 (100 trials) | Optimization1 (200 trials) | Optimization1 (400 trials) | Optimization3 (Hybrid) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Annthyroid (A1) | 0.437 / 0.732 | 0.437 / 0.732 | 0.694 / 0.892 | 0.694 / 0.892 | 0.694 / 0.892 | 0.589 / 0.882 | 0.598 / 0.882 | 0.601 / 0.882 | 0.713 / 0.893 |
| Annthyroid (A2) | 0.427 / 0.692 | 0.427 / 0.692 | 0.633 / 0.881 | 0.727 / 0.881 | 0.722 / 0.88 | 0.699 / 0.877 | 0.701 / 0.878 | 0.727 / 0.881 | 0.716 / 0.881 |
| Annthyroid (A3) | 0.278 / 0.775 | 0.278 / 0.775 | 0.359 / 0.817 | 0.382 / 0.876 | 0.421 / 0.876 | 0.381 / 0.789 | 0.383 / 0.802 | 0.383 / 0.812 | 0.604 / 0.846 |
| CreditA (C1) | 0.800 / 0.990 | 0.800 / 0.990 | 0.903 / 0.996 | 0.903 / 0.997 | 0.891 / 0.996 | 0.831 / 0.996 | 0.851 / 0.996 | 0.881 / 0.997 | 0.903 / 0.996 |
| CreditA (C2) | 0.993 / 0.999 | 0.993 / 0.999 | 0.993 / 1 | 0.993 / 1 | 0.996 / 1 | 0.996 / 0.999 | 0.996 / 0.999 | 0.996 / 0.999 | 0.996 / 1 |
| CreditA (C3) | 0.978 / 0.997 | 0.978 / 0.997 | 0.98 / 0.998 | 0.98 / 0.998 | 0.982 / 0.998 | 0.981 / 0.998 | 0.982 / 0.998 | 0.982 / 0.998 | 0.983 / 0.998 |
| German (G1) | 0.561 / 0.987 | 0.561 / 0.987 | 0.57 / 0.989 | 0.604 / 0.991 | 0.607 / 0.991 | 0.589 / 0.99 | 0.604 / 0.99 | 0.604 / 0.99 | 0.605 / 0.991 |
| German (G2) | 0.543 / 0.986 | 0.543 / 0.986 | 0.619 / 0.99 | 0.619 / 0.99 | 0.582 / 0.991 | 0.586 / 0.989 | 0.589 / 0.99 | 0.589 / 0.991 | 0.591 / 0.991 |
| German (G3) | 0.501 / 0.996 | 0.501 / 0.996 | 0.715 / 0.998 | 0.799 / 0.998 | 0.679 / 0.998 | 0.761 / 0.998 | 0.768 / 0.998 | 0.768 / 0.998 | 0.799 / 0.998 |
| Heart (H1) | 0.931 / 0.990 | 0.931 / 0.990 | 0.986 / 0.999 | 0.986 / 0.999 | 0.975 / 0.997 | 0.946 / 0.997 | 0.966 / 1 | 0.986 / 1 | 0.986 / 0.999 |
| Heart (H2) | 0.973 / 0.998 | 0.973 / 0.998 | 0.991 / 0.999 | 0.991 / 0.999 | 1 / 1 | 1 / 0.999 | 1 / 1 | 1 / 1 | 0.983 / 1 |
| Heart (H3) | 0.817 / 0.988 | 0.817 / 0.988 | 1 / 1 | 1 / 1 | 0.861 / 0.994 | 1 / 0.996 | 1 / 0.998 | 1 / 1 | 1 / 1 |
| Lymphography (L1) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Lymphography (L2) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Lymphography (L3) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Mammography (MA1) | 0.355 / 0.893 | 0.355 / 0.893 | 0.565 / 0.919 | 0.565 / 0.926 | 0.565 / 0.926 | 0.417 / 0.905 | 0.446 / 0.917 | 0.516 / 0.917 | 0.501 / 0.91 |
| Mammography (MA2) | 0.072 / 0.774 | 0.072 / 0.774 | 0.136 / 0.832 | 0.138 / 0.836 | 0.175 / 0.827 | 0.125 / 0.794 | 0.132 / 0.799 | 0.133 / 0.799 | 0.175 / 0.836 |
| Mammography (MA3) | 0.187 / 0.788 | 0.187 / 0.788 | 0.342 / 0.781 | 0.445 / 0.877 | 0.448 / 0.877 | 0.39 / 0.833 | 0.42 / 0.842 | 0.44 / 0.872 | 0.448 / 0.875 |
| Mushroom (M1) | 0.920 / 0.985 | 0.920 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 |
| Mushroom (M2) | 0.898 / 0.940 | 0.898 / 0.940 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 |
| Mushroom (M3) | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 |
| Musk (MU1) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Musk (MU2) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Musk (MU3) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Thyroid (TH1) | 0.716 / 0.985 | 0.716 / 0.985 | 0.798 / 0.991 | 0.8 / 0.991 | 0.8 / 0.991 | 0.799 / 0.991 | 0.799 / 0.991 | 0.8 / 0.991 | 0.799 / 0.991 |
| Thyroid (TH2) | 0.761 / 0.985 | 0.761 / 0.985 | 0.851 / 0.995 | 0.929 / 0.997 | 0.94 / 0.996 | 0.894 / 0.995 | 0.895 / 0.996 | 0.896 / 0.996 | 0.94 / 0.996 |
| Thyroid (TH3) | 0.852 / 0.992 | 0.852 / 0.992 | 0.882 / 0.996 | 0.897 / 0.996 | 0.884 / 0.996 | 0.873 / 0.995 | 0.873 / 0.996 | 0.874 / 0.996 | 0.885 / 0.996 |
| WDBC (W1) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| WDBC (W2) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| WDBC (W3) | 0.921 / 0.995 | 0.921 / 0.995 | 0.979 / 0.996 | 0.979 / 1 | 1 / 1 | 0.979 / 0.999 | 0.979 / 0.999 | 0.983 / 0.999 | 1 / 1 |
| **Average** | **0.756 / 0.948** | **0.756 / 0.948** | **0.819 / 0.966** | **0.833 / 0.972** | **0.826 / 0.971** | **0.814 / 0.964** | **0.818 / 0.966** | **0.824 / 0.967** | **0.84 / 0.97** |

The subspace-outlier ideas in `Idea's/5_3WNCROD_subspace_outlier_report.md` have no implementation or result CSVs yet and are therefore not represented above.

### Robust neighborhood-radius experiments

The following table reports the 30-subset results for the single-global-$\lambda$ robust-radius variants. The baseline column is the recorded `std` run from `result/2_Running Time Optimised/`. Each cell is `AP / ROC-AUC`.

| Dataset | Baseline (`std`) | R1 Winsorized | R2 Safe-MAD | R3 Gated-MAD | R4 Gated-Winsor | R5 Shrinkage | R6 Ratio-capped | R7 Upper-tail Winsorized | R8 Type-aware Gower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Annthyroid (A1) | 0.437 / 0.732 | 0.524 / 0.903 | 0.629 / 0.957 | 0.750 / 0.984 | 0.523 / 0.898 | 0.694 / 0.980 | 0.750 / 0.984 | 0.513 / 0.897 | 0.437 / 0.748 |
| Annthyroid (A2) | 0.427 / 0.692 | 0.546 / 0.891 | 0.697 / 0.973 | 0.816 / 0.988 | 0.610 / 0.914 | 0.813 / 0.986 | 0.816 / 0.988 | 0.562 / 0.880 | 0.472 / 0.768 |
| Annthyroid (A3) | 0.278 / 0.775 | 0.363 / 0.885 | 0.485 / 0.962 | 0.667 / 0.982 | 0.396 / 0.926 | 0.610 / 0.978 | 0.667 / 0.982 | 0.353 / 0.882 | 0.266 / 0.776 |
| CreditA (C1) | 0.800 / 0.990 | 0.806 / 0.990 | 0.707 / 0.982 | 0.683 / 0.981 | 0.793 / 0.990 | 0.676 / 0.979 | 0.760 / 0.988 | 0.806 / 0.990 | 0.675 / 0.978 |
| CreditA (C2) | 0.993 / 0.999 | 0.990 / 0.999 | 0.954 / 0.995 | 0.963 / 0.996 | 0.990 / 0.999 | 0.958 / 0.995 | 0.993 / 0.999 | 0.990 / 0.999 | 0.930 / 0.994 |
| CreditA (C3) | 0.978 / 0.997 | 0.976 / 0.997 | 0.914 / 0.986 | 0.906 / 0.985 | 0.976 / 0.996 | 0.905 / 0.985 | 0.959 / 0.994 | 0.976 / 0.997 | 0.870 / 0.974 |
| German (G1) | 0.561 / 0.987 | 0.571 / 0.988 | 0.537 / 0.986 | 0.561 / 0.987 | 0.561 / 0.987 | 0.554 / 0.987 | 0.561 / 0.987 | 0.571 / 0.988 | 0.482 / 0.982 |
| German (G2) | 0.543 / 0.986 | 0.534 / 0.987 | 0.550 / 0.983 | 0.543 / 0.986 | 0.543 / 0.986 | 0.534 / 0.986 | 0.543 / 0.986 | 0.534 / 0.987 | 0.515 / 0.983 |
| German (G3) | 0.501 / 0.996 | 0.463 / 0.995 | 0.463 / 0.995 | 0.501 / 0.996 | 0.501 / 0.996 | 0.450 / 0.995 | 0.501 / 0.996 | 0.463 / 0.995 | 0.488 / 0.994 |
| Heart (H1) | 0.931 / 0.990 | 0.921 / 0.986 | 0.958 / 0.994 | 0.931 / 0.990 | 0.931 / 0.990 | 0.928 / 0.985 | 0.931 / 0.990 | 0.921 / 0.986 | 0.921 / 0.979 |
| Heart (H2) | 0.973 / 0.998 | 0.983 / 0.998 | 0.973 / 0.998 | 0.973 / 0.998 | 0.973 / 0.998 | 0.973 / 0.998 | 0.973 / 0.998 | 0.983 / 0.998 | 0.983 / 0.998 |
| Heart (H3) | 0.817 / 0.988 | 0.813 / 0.990 | 0.875 / 0.992 | 0.817 / 0.988 | 0.817 / 0.988 | 0.817 / 0.990 | 0.817 / 0.988 | 0.875 / 0.992 | 0.727 / 0.978 |
| Lymphography (L1) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Lymphography (L2) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Lymphography (L3) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Mammography (MA1) | 0.355 / 0.893 | 0.239 / 0.895 | 0.200 / 0.861 | 0.302 / 0.858 | 0.310 / 0.889 | 0.286 / 0.863 | 0.302 / 0.858 | 0.239 / 0.895 | 0.268 / 0.887 |
| Mammography (MA2) | 0.072 / 0.774 | 0.087 / 0.763 | 0.130 / 0.740 | 0.120 / 0.717 | 0.068 / 0.766 | 0.124 / 0.712 | 0.120 / 0.717 | 0.087 / 0.763 | 0.051 / 0.770 |
| Mammography (MA3) | 0.187 / 0.788 | 0.148 / 0.777 | 0.123 / 0.781 | 0.212 / 0.774 | 0.201 / 0.786 | 0.216 / 0.776 | 0.212 / 0.774 | 0.148 / 0.777 | 0.277 / 0.829 |
| Mushroom (M1) | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 | 0.920 / 0.985 |
| Mushroom (M2) | 0.898 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 | 0.899 / 0.940 |
| Mushroom (M3) | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 |
| Musk (MU1) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Musk (MU2) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Musk (MU3) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Thyroid (TH1) | 0.716 / 0.985 | 0.621 / 0.985 | 0.528 / 0.979 | 0.750 / 0.968 | 0.615 / 0.978 | 0.698 / 0.976 | 0.750 / 0.968 | 0.619 / 0.984 | 0.714 / 0.986 |
| Thyroid (TH2) | 0.761 / 0.985 | 0.702 / 0.989 | 0.760 / 0.985 | 0.756 / 0.987 | 0.752 / 0.987 | 0.760 / 0.983 | 0.756 / 0.987 | 0.696 / 0.989 | 0.746 / 0.971 |
| Thyroid (TH3) | 0.852 / 0.992 | 0.786 / 0.995 | 0.737 / 0.993 | 0.758 / 0.990 | 0.761 / 0.994 | 0.740 / 0.992 | 0.758 / 0.990 | 0.778 / 0.995 | 0.818 / 0.991 |
| WDBC (W1) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.663 / 0.770 |
| WDBC (W2) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| WDBC (W3) | 0.921 / 0.995 | 0.903 / 0.993 | 0.903 / 0.993 | 0.921 / 0.995 | 0.921 / 0.995 | 0.903 / 0.993 | 0.921 / 0.995 | 0.903 / 0.993 | 0.634 / 0.863 |
| **Average** | 0.756 / 0.948 | 0.752 / 0.964 | 0.756 / 0.968 | 0.783 / 0.968 | 0.761 / 0.966 | 0.774 / 0.968 | 0.789 / 0.969 | 0.753 / 0.963 | 0.717 / 0.937 |

R7 used the asymmetric upper-tail Winsorized scale with $\alpha=0.05$; the Huber M-scale mode was implemented but is not included in this table because no Huber run was recorded. R8 uses Gower-style distance: normalized absolute distance for numerical attributes and exact-match dissimilarity for nominal attributes.

Among the recorded robust-radius variants, R6 remains the strongest overall robust-radius result by mean AP/ROC-AUC among R1-R6. R7 has mean AP **0.753** and mean ROC-AUC **0.963**, close to R1 and below R6. R8 has mean AP **0.717** and mean ROC-AUC **0.937**, so the current global Gower formulation does not improve the benchmark average and particularly harms WDBC and several mixed-data subsets. These results should be treated as the current recorded outputs, not as evidence that every type-aware distance formulation is ineffective.

### Average performance across all 30 subsets

The following summary adds dataset-wide means to the per-subset results above. FeatureWise2 and FeatureWise3 use their latest recorded passes (Pass 5 and Pass 4); the optimization rows show each recorded evaluation/trial budget. The hybrid result is included from its separate 30-subset run, and the last six rows are the robust-radius variants.

| Implementation / run | Mean AP | Mean ROC-AUC | Subsets |
|---|---:|---:|---:|
| Paper reference | 0.756 | 0.948 | 30 |
| Reproduction (global lambda) | 0.756 | 0.948 | 30 |
| Runtime-optimized (global lambda) | 0.756 | 0.948 | 30 |
| FeatureWise (one pass) | 0.819 | 0.966 | 30 |
| FeatureWise2 (Pass 5) | 0.833 | 0.972 | 30 |
| FeatureWise3 (Pass 4) | 0.826 | 0.971 | 30 |
| Optuna TPE (100 trials) | 0.814 | 0.964 | 30 |
| Optuna TPE (200 trials) | 0.818 | 0.966 | 30 |
| Optuna TPE (400 trials) | 0.824 | 0.967 | 30 |
| Hybrid DE + coordinate polish | 0.840 | 0.970 | 30 |
| R1 Winsorized std | 0.752 | 0.964 | 30 |
| R2 Safe-MAD | 0.756 | 0.968 | 30 |
| R3 Inflation-gated MAD | 0.783 | 0.968 | 30 |
| R4 Inflation-gated Winsorized | 0.761 | 0.966 | 30 |
| R5 Shrinkage-gated | 0.774 | 0.968 | 30 |
| R6 Ratio-capped gated MAD | 0.789 | 0.969 | 30 |
| R7 Upper-tail Winsorized std | 0.753 | 0.963 | 30 |
| R8 Type-aware Gower distance | 0.717 | 0.937 | 30 |

The averages are computed from the unrounded 30 per-subset values in the source CSVs and then rounded to three decimals, so they may differ by `0.001` from the average row printed inside a CSV that was computed from already-rounded per-subset values. The paper reference means come from the paper-reported columns (`0.7558 / 0.9481`, shown here as `0.756 / 0.948`).

### Statistical comparison against the paper baselines

`result/20_Important test/run_friedman_nemenyi.py` compares the one-pass `3WNCROD-FW` (the FeatureWise variant from `result/3_FeatureWise/`) with the 14 algorithms from the baseline paper (Tables 6 and 7 of the paper) over the 30 subsets, using tie-corrected Friedman tests followed by Nemenyi post-hoc comparisons at $\alpha = 0.05$. Key recorded results:

- **ROC-AUC:** Friedman $\tau_F(14, 406) = 974.7851$, $p < 0.001$; Nemenyi critical difference $CD = 3.9159$. `3WNCROD-FW` has average rank **2.5667** (rank **1 of 15**). Its Nemenyi group is `{3WNCROD-FW, 3WNCROD, WFRDA}`, and it differs significantly from 12 of the paper methods.
- **AP:** Friedman $\tau_F(14, 406) = 355.8451$, $p < 0.001$; $CD = 3.9159$. `3WNCROD-FW` has average rank **2.2833** (rank **1 of 15**) with the same Nemenyi group and 12 significant pairwise differences.
- **Direct comparison with the paper's 3WNCROD:** on ROC-AUC, FeatureWise wins on 20 subsets, ties on 9, and loses on 1 (mean difference `+0.017633`); on AP it wins on 18, ties on 12, and loses on 0 (mean difference `+0.063067`).
- **Reproduction control:** the paper's critical difference was reproduced (`3.6223` recomputed vs `3.6227` reported), and the paper's Nemenyi significance pattern for 3WNCROD was reproduced. The paper's reported Friedman statistic (`10.0433`) was **not** reproduced with the standard formula on the published tables (recomputed `280.4139` for the 14 paper methods), so the report uses the standard formula and records the discrepancy in `Analysis_Manifest.json`.
- A sensitivity analysis in which FeatureWise replaces the paper's 3WNCROD (14 methods total) is included as `*_Replacement_14` files and charts.

This analysis covers only the one-pass FeatureWise variant; the robust-radius variants are not part of the 15-method comparison.

### Search and best-$\lambda$ execution times

Times are mean seconds per subset (not totals across the 30 subsets), computed over the subsets that have a recorded time. "Best AP/ROC run" is the time for one 3WNCROD execution using the $\lambda$ (or $\lambda$ vector) selected for that metric. Search time is the recorded end-to-end search duration (for the robust-radius rows, the shared sweep time). The timing CSVs for FeatureWise2 Pass 5, FeatureWise3 Pass 4, all three Optuna budgets, and Optimization3 do not record timings for the three Musk subsets (`MU1`–`MU3`), so those means use **27 of 30** subsets; the remaining rows use all 30. These measurements depend on the execution environment and are not directly comparable to the paper's reported times.

| Implementation / run | Mean search time (s/subset) | One run with best AP lambda (s) | One run with best ROC-AUC lambda (s) | Timed subsets |
|---|---:|---:|---:|---:|
| Reproduction (global lambda) | 131.45 | 11.81 | 11.79 | 30/30 |
| Runtime-optimized (global lambda) | 6.1572 | 0.5896 | 0.6037 | 30/30 |
| FeatureWise (one pass) | 81.1323 | 0.4718 | 0.4616 | 30/30 |
| FeatureWise2 (Pass 5) | 225.1869 | 0.2730 | 0.2660 | 27/30 |
| FeatureWise3 (Pass 4) | 258.7987 | 0.2860 | 0.2910 | 27/30 |
| Optuna TPE (100 trials) | 60.4855 | 0.3260 | 0.3272 | 27/30 |
| Optuna TPE (200 trials) | 96.7902 | 0.2541 | 0.2610 | 27/30 |
| Optuna TPE (400 trials) | 205.0098 | 0.2928 | 0.2781 | 27/30 |
| Hybrid DE + coordinate polish | 300.9546 | 0.2632 | 0.2643 | 27/30 |
| R1 Winsorized std (`9(std)`) | 5.4148 | 0.5593 | 0.5680 | 30/30 |
| R1.1 Winsorized std (`9.1(median)`) | 4.6091 | 0.4591 | 0.4580 | 30/30 |
| R2 Safe-MAD | 6.9034 | 0.7122 | 0.6995 | 30/30 |
| R3 Inflation-gated MAD | 4.9445 | 0.4636 | 0.4655 | 30/30 |
| R4 Inflation-gated Winsorized | 5.4554 | 0.4669 | 0.4817 | 30/30 |
| R5 Shrinkage-gated | 4.6876 | 0.4586 | 0.4567 | 30/30 |
| R6 Ratio-capped gated MAD | 4.8406 | 0.4828 | 0.4765 | 30/30 |

### Current reproduction runtime

In `result/1_reproduction/Table2_RunningTime_Comparison.csv`, sweeping 20 $\lambda$ values across all 30 subsets takes **3,943.57 seconds (~1 h 6 min)** in total (mean **131.45 s/subset**, ranging from **0.04 s** on `L2` to **589.97 s** on `MA1`), excluding data loading and chart export. By contrast, the runtime-optimized implementation's canonical run has a mean search time of **6.1572 s/subset** (about **21× lower** than the reproduction run), with the same recorded scores.

---

## Reproducibility notes and caveats

- **The source CSVs in `result/` are authoritative.** Tables in this README were checked against those CSVs; the main performance table matches every per-subset cell and average.
- **Archived snapshots:** `result/1_reproduction/1/` is an older snapshot whose per-subset values equal the current ones but whose printed `average` AP row is wrong (`0.7756` instead of the actual `0.7560`); use the root-level tables. `result/2_Running Time Optimised/1_Top/` and `.../2/` record earlier timing runs with the same scores but different times (for example `5.5917 s` mean search in `1_Top`); the root-level tables are the current runner's output and are the ones used above.
- **Timing values are machine-dependent.** Use them for relative comparisons within a run, not as absolute claims about another environment.
- **Stale names inside code:** several runner docstrings and help texts still mention older folders or variants (such as `Run_custom_lambda.py`, `3.1_FeatureWise1.1`, or `6_Metaheuristics`). Those files do not exist in the current tree; the runnable scripts are the `Run_*.py` / `run_reproduction.py` files listed in the implementation catalog.
- **R5/R6/R7/R8 and the reports:** `Idea's/4.1`–`4.4` were written before R5 and R6 were recorded and still refer to them as planned. `4.4` also refers to the removed `14_RR_Opt` experiment. R7/R8 results are newer than those reports and the CSV outputs under `result/` are authoritative. R7's Huber mode has no recorded benchmark output yet.

---

## Reference

- X. Zhang, Z. Yuan, and D. Miao, *"Outlier Detection Using Three-Way Neighborhood Characteristic Regions and Corresponding Fusion Measurement,"* IEEE Transactions on Knowledge and Data Engineering, vol. 36, no. 5, pp. 2082–2095, May 2024, doi: `10.1109/TKDE.2023.3312108`.
