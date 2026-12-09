# 3WNCROD Thesis Research Repository

This repository contains the experimental code, benchmark datasets, and evaluation pipeline used in the thesis work around 3WNCROD and its variants for anomaly detection.

The project is a research workspace rather than a final packaged library. It is organized around reproducible benchmark runs, runtime-optimized implementations, and feature-wise extensions of the original method.

---

## Project goal

The main objective is to study and compare anomaly-detection performance for benchmark datasets using the 3WNCROD family of methods. The repository includes:

- baseline reproduction experiments
- optimized runtime implementations
- feature-wise lambda search variants
- comparison against paper-reported results
- dataset loading and metric evaluation utilities

---

## Current repository layout

```text
.
├── README.md
├── main.py
├── baseline/
│   ├── Code/
│   ├── datasets/
│   └── papers/
├── data_loaders/
│   ├── __init__.py
│   ├── base.py
│   ├── criteria.py
│   └── loader.py
├── evaluators/
│   ├── __init__.py
│   └── metrics.py
├── implementations/
│   ├── 1_reproduction/
│   │   ├── run_reproduction.py
│   │   ├── wncrod.py
│   │   └── paper_reference.py
│   ├── 2_Running Time Optimised/
│   │   ├── Run_optimised.py
│   │   ├── wncrod_optimized.py
│   │   └── ...
│   ├── 3_FeatureWise/
│   │   ├── Run_custom_lambda.py
│   │   ├── Run_featurewise.py
│   │   └── wncrod_featurewise.py
│   ├── 4_FeatureWise2/
│   │   └── Run_multipass_featurewise.py
│   ├── 5_FeatureWise3/
│   │   ├── Run_featurewise3.py
│   │   └── wncrod_featurewise3.py
│   ├── 6_Metaheuristics/
│   │   ├── lambda_search.py
│   │   └── Run_metaheuristic_benchmark.py
│   ├── 6_Optimization1/
│   │   ├── Run_optuna.py
│   │   └── wncrod_optuna.py
│   ├── 7_Optimization2/
│   │   ├── Run_cmaes.py
│   │   └── wncrod_cmaes.py
│   └── 8_Optimization3/
├── Idea's/
│   ├── 1_featurewise_search_strategies.md
│   └── 2_metaheuristic_search_report.md
├── result/
│   ├── 1_reproduction/
│   ├── 2_Running Time Optimised/
│   ├── 3_FeatureWise/
│   ├── 4_FeatureWise2/
│   ├── 5_FeatureWise3/
│   ├── 6_Metaheuristics/
│   ├── 6_Optimization1/
│   │   ├── trials_100/
│   │   ├── trials_200/
│   │   └── trials_400/
│   ├── 7_Optimization2/
│   │   ├── MaxFevals100/
│   │   ├── MaxFevals200/
│   │   └── MaxFevals400/
│   └── 8_Optimization3/
└── .gitignore
```

---

## Main code areas

### baseline/

This folder holds the reference benchmark materials used for comparison and reproduction.

It includes:

- MATLAB/Python reference implementations under `baseline/Code/`
- benchmark datasets under `baseline/datasets/`
- paper-related notes and supporting files under `baseline/papers/`

### data_loaders/

Responsible for dataset loading and subset definitions used in the benchmark pipeline.

Key files:

- `data_loaders/criteria.py` — benchmark subset metadata and selection rules
- `data_loaders/loader.py` — data loading helpers
- `data_loaders/base.py` — common dataset abstractions and defaults

### evaluators/

Contains the evaluation logic used to score predictions.

Typical metrics include:

- ROC-AUC
- Average Precision (AP)
- runtime-aware benchmark summaries

### implementations/

This is the active execution layer of the project. It contains the runnable experimental scripts and the core algorithm variants.

Implemented experiments:

1. `implementations/1_reproduction`
   - Reimplements the paper's original global-lambda experiment. It evaluates
     20 values (`0.1`–`2.0`, step `0.1`) for each of the 30 subsets, selects
     the best lambda independently for AP and ROC-AUC, and saves comparison
     tables, lambda curves, and sensitivity plots.

2. `implementations/2_Running Time Optimised`
   - A computationally optimized implementation of the same scoring method
     and global-lambda sweep, retaining the benchmark workflow and outputs.

3. `implementations/3_FeatureWise`
   - Replaces the shared lambda with a separate `lambda_j` for each active,
     non-constant numerical feature. Greedy coordinate ascent tests the
     `0.1`–`3.0` grid (step `0.1`), starts from all ones, and holds other
     coordinates fixed. AP and ROC-AUC are optimized separately, with early
     stopping at a perfect score. `Run_custom_lambda.py` also evaluates a
     user-supplied vector.

4. `implementations/4_FeatureWise2`
   - Repeats coordinate-ascent passes, initializing each pass from the best
     vector found in the previous one. It stops at a perfect score, stagnation,
     or the configured pass limit, and saves pass-specific results.

5. `implementations/5_FeatureWise3`
   - A stricter multi-pass search variant with convergence checks across
     passes, perfect-score stopping, and cumulative runtime reporting.

6. `implementations/6_Metaheuristics`
   - A shared benchmark harness for local, population-based, and
     metaheuristic lambda searches, including coordinate descent, random
     search, Nelder-Mead, CMA-ES, DE, PSO, GA, BRKGA, ant-colony search,
     simulated annealing, and Optuna TPE. It also compares CMA-ES without its
     convergence tolerance and hybrids that pair DE or CMA-ES with coordinate
     polishing. Methods use a common evaluation budget and the same
     `0.1`-step lambda grid by default; raw and grid-projected results,
     evaluation counts, and runtimes are recorded.
     The saved benchmark is currently a single-subset smoke test, not a full
     comparison across all datasets.

7. `implementations/6_Optimization1`
   - Jointly searches active feature lambdas with Optuna's TPE sampler, so
     candidate vectors can account for interactions between features. The
     search uses `[0.1, 3.0]` at step `0.1`, starts with the all-ones vector,
     and can stop when the target metric reaches `1.0`. Saved result groups
     cover 100, 200, and 400 trials for AP and ROC-AUC.

8. `implementations/7_Optimization2`
   - Uses CMA-ES (`pycma`) to jointly optimize the active feature lambdas.
     It starts from all ones (`sigma0 = 0.3`), searches `[0.1, 3.0]` on the
     `0.1` grid, and supports early stopping at a perfect score. Saved runs
     cover budgets of 100, 200, and 400 function evaluations per metric.

9. `implementations/8_Optimization3`
   - A two-stage hybrid (memetic) search: DE or CMA-ES explores the continuous
     `[0.1, 3.0]` space, then the best candidate is snapped to the `0.1` grid
     and refined with greedy coordinate ascent. The default configuration is
     300 global evaluations and up to two polishing passes per metric.

### result/

Contains generated outputs from the experiments, including:

- comparison tables (`Table1_Performance_Comparison*.csv` and `Table2_RunningTime_Comparison*.csv`)
- time measurements
- charts/plots (under `1_reproduction/Charts/` and `2_Running Time Optimised/charts/`)
- budget-grouped subdirectories under `6_Optimization1/` (`trials_100/`, `trials_200/`, `trials_400/`) and `7_Optimization2/` (`MaxFevals100/`, `MaxFevals200/`, `MaxFevals400/`)
- a single-subset AP smoke test on `H2` (budget `120`, seed `1`) under `6_Metaheuristics/`

### Current reproduction runtime

The latest recorded reproduction run is summarized in
`result/1_reproduction/Table2_RunningTime_Comparison.csv`. It sweeps 20 lambda
values for each of the 30 subsets. The recorded per-subset search times sum to
**9,242 seconds (about 2 hours 34 minutes)**, averaging **308 seconds per
subset**. The range is about **0.77 seconds (L2)** to **3,300.52 seconds
(MU1)**. These are aggregate search-loop times from the recorded run, not a
hardware-independent performance guarantee; loading, output generation, and
chart creation are outside that measurement. The paper's reported times in
the same CSV average about 20 seconds per subset, but the implementations and
execution environments differ, so this is not a controlled speed comparison.

## Benchmark results: AP and ROC-AUC

The table below reports the recorded Average Precision (AP) and ROC-AUC for all
30 benchmark subsets. Each result cell is formatted as `AP / ROC-AUC`; execution
time, lambda vectors, and paper-reference values are intentionally omitted.
The values are transcribed from the corresponding performance CSVs in `result/`.
The reproduction and runtime-optimized runs have identical recorded scores, but
are shown separately because they are distinct implementations. The three
`Optimization1` columns show the recorded Optuna TPE runs (`100`, `200`, and `400`
trials, seed `42`, lambda step `0.1`), and the three `Optimization2` columns show
the recorded CMA-ES runs (`100`, `200`, and `400` max function evaluations,
`sigma0 = 0.3`, seed `42`, lambda step `0.1`).

`FeatureWise2 P5` and `FeatureWise3 P4` report the corresponding saved pass
outputs; the intermediate pass columns are omitted here. The final row reports
the average scores recorded in each performance CSV.

| Dataset | Reproduction | Optimized | FeatureWise | FeatureWise2 P5 | FeatureWise3 P4 | Optimization1 (100 trials) | Optimization1 (200 trials) | Optimization1 (400 trials) | Optimization2 (100 evals) | Optimization2 (200 evals) | Optimization2 (400 evals) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Annthyroid (A1) | 0.437 / 0.732 | 0.437 / 0.732 | 0.694 / 0.892 | 0.694 / 0.892 | 0.694 / 0.892 | 0.589 / 0.882 | 0.598 / 0.882 | 0.601 / 0.882 | 0.611 / 0.864 | 0.67 / 0.872 | 0.713 / 0.893 |
| Annthyroid (A2) | 0.427 / 0.692 | 0.427 / 0.692 | 0.633 / 0.881 | 0.727 / 0.881 | 0.722 / 0.88 | 0.699 / 0.877 | 0.701 / 0.878 | 0.727 / 0.881 | 0.479 / 0.877 | 0.556 / 0.877 | 0.563 / 0.881 |
| Annthyroid (A3) | 0.278 / 0.775 | 0.278 / 0.775 | 0.359 / 0.817 | 0.382 / 0.876 | 0.421 / 0.876 | 0.381 / 0.789 | 0.383 / 0.802 | 0.383 / 0.812 | 0.383 / 0.803 | 0.383 / 0.833 | 0.383 / 0.847 |
| CreditA (C1) | 0.800 / 0.990 | 0.800 / 0.990 | 0.903 / 0.996 | 0.903 / 0.997 | 0.891 / 0.996 | 0.831 / 0.996 | 0.851 / 0.996 | 0.881 / 0.997 | 0.817 / 0.991 | 0.823 / 0.992 | 0.823 / 0.992 |
| CreditA (C2) | 0.993 / 0.999 | 0.993 / 0.999 | 0.993 / 1 | 0.993 / 1 | 0.996 / 1 | 0.996 / 0.999 | 0.996 / 0.999 | 0.996 / 0.999 | 0.993 / 1 | 0.993 / 1 | 0.993 / 1 |
| CreditA (C3) | 0.978 / 0.997 | 0.978 / 0.997 | 0.98 / 0.998 | 0.98 / 0.998 | 0.982 / 0.998 | 0.981 / 0.998 | 0.982 / 0.998 | 0.982 / 0.998 | 0.981 / 0.998 | 0.981 / 0.998 | 0.981 / 0.998 |
| German (G1) | 0.561 / 0.987 | 0.561 / 0.987 | 0.57 / 0.989 | 0.604 / 0.991 | 0.607 / 0.991 | 0.589 / 0.99 | 0.604 / 0.99 | 0.604 / 0.99 | 0.59 / 0.99 | 0.607 / 0.99 | 0.607 / 0.99 |
| German (G2) | 0.543 / 0.986 | 0.543 / 0.986 | 0.619 / 0.99 | 0.619 / 0.99 | 0.582 / 0.991 | 0.586 / 0.989 | 0.589 / 0.99 | 0.589 / 0.991 | 0.558 / 0.99 | 0.572 / 0.99 | 0.601 / 0.991 |
| German (G3) | 0.501 / 0.996 | 0.501 / 0.996 | 0.715 / 0.998 | 0.799 / 0.998 | 0.679 / 0.998 | 0.761 / 0.998 | 0.768 / 0.998 | 0.768 / 0.998 | 0.585 / 0.997 | 0.585 / 0.997 | 0.61 / 0.997 |
| Heart (H1) | 0.931 / 0.990 | 0.931 / 0.990 | 0.986 / 0.999 | 0.986 / 0.999 | 0.975 / 0.997 | 0.946 / 0.997 | 0.966 / 1 | 0.986 / 1 | 0.931 / 0.991 | 0.931 / 0.994 | 0.943 / 0.994 |
| Heart (H2) | 0.973 / 0.998 | 0.973 / 0.998 | 0.991 / 0.999 | 0.991 / 0.999 | 1 / 1 | 1 / 0.999 | 1 / 1 | 1 / 1 | 0.983 / 0.998 | 0.991 / 0.998 | 0.991 / 0.998 |
| Heart (H3) | 0.817 / 0.988 | 0.817 / 0.988 | 1 / 1 | 1 / 1 | 0.861 / 0.994 | 1 / 0.996 | 1 / 0.998 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Lymphography (L1) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Lymphography (L2) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Lymphography (L3) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Mammography (MA1) | 0.355 / 0.893 | 0.355 / 0.893 | 0.565 / 0.919 | 0.565 / 0.926 | 0.565 / 0.926 | 0.417 / 0.905 | 0.446 / 0.917 | 0.516 / 0.917 | 0.479 / 0.906 | 0.508 / 0.918 | 0.559 / 0.925 |
| Mammography (MA2) | 0.072 / 0.774 | 0.072 / 0.774 | 0.136 / 0.832 | 0.138 / 0.836 | 0.175 / 0.827 | 0.125 / 0.794 | 0.132 / 0.799 | 0.133 / 0.799 | 0.09 / 0.804 | 0.11 / 0.812 | 0.113 / 0.816 |
| Mammography (MA3) | 0.187 / 0.788 | 0.187 / 0.788 | 0.342 / 0.781 | 0.445 / 0.877 | 0.448 / 0.877 | 0.39 / 0.833 | 0.42 / 0.842 | 0.44 / 0.872 | 0.309 / 0.779 | 0.344 / 0.798 | 0.363 / 0.841 |
| Mushroom (M1) | 0.920 / 0.985 | 0.920 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 | 0.92 / 0.985 |
| Mushroom (M2) | 0.898 / 0.940 | 0.898 / 0.940 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 | 0.898 / 0.94 |
| Mushroom (M3) | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 | 0.753 / 0.979 |
| Musk (MU1) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Musk (MU2) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Musk (MU3) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Thyroid (TH1) | 0.716 / 0.985 | 0.716 / 0.985 | 0.798 / 0.991 | 0.8 / 0.991 | 0.8 / 0.991 | 0.799 / 0.991 | 0.799 / 0.991 | 0.8 / 0.991 | 0.777 / 0.99 | 0.795 / 0.99 | 0.8 / 0.991 |
| Thyroid (TH2) | 0.761 / 0.985 | 0.761 / 0.985 | 0.851 / 0.995 | 0.929 / 0.997 | 0.94 / 0.996 | 0.894 / 0.995 | 0.895 / 0.996 | 0.896 / 0.996 | 0.782 / 0.989 | 0.805 / 0.996 | 0.814 / 0.996 |
| Thyroid (TH3) | 0.852 / 0.992 | 0.852 / 0.992 | 0.882 / 0.996 | 0.897 / 0.996 | 0.884 / 0.996 | 0.873 / 0.995 | 0.873 / 0.996 | 0.874 / 0.996 | 0.87 / 0.996 | 0.882 / 0.996 | 0.883 / 0.996 |
| WDBC (W1) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| WDBC (W2) | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| WDBC (W3) | 0.921 / 0.995 | 0.921 / 0.995 | 0.979 / 0.996 | 0.979 / 1 | 1 / 1 | 0.979 / 0.999 | 0.979 / 0.999 | 0.983 / 0.999 | 0.929 / 0.983 | 0.929 / 0.991 | 0.994 / 0.995 |
| **Average** | **0.756 / 0.948** | **0.756 / 0.948** | **0.819 / 0.966** | **0.833 / 0.972** | **0.826 / 0.971** | **0.814 / 0.964** | **0.818 / 0.966** | **0.824 / 0.967** | **0.791 / 0.962** | **0.801 / 0.965** | **0.81 / 0.968** |

The user-supplied lambda runner writes per-run summaries under
`implementations/3_FeatureWise/custom_results/`. The `6_Metaheuristics` harness
currently has only a single-subset AP smoke test on `H2` (budget `120`, seed `1`)
in `result/6_Metaheuristics/`. Because neither has a full 30-subset benchmark
pass CSV, they are not represented as columns in the table above.

### Average performance across all 30 subsets

The following summary keeps the per-subset results above and adds their
dataset-wide means. FeatureWise2 and FeatureWise3 use their latest recorded
passes (Pass 5 and Pass 4); the optimization rows show each recorded
evaluation/trial budget. The hybrid result is included from its separate
30-subset run.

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
| CMA-ES (100 evaluations) | 0.791 | 0.962 | 30 |
| CMA-ES (200 evaluations) | 0.801 | 0.965 | 30 |
| CMA-ES (400 evaluations) | 0.810 | 0.968 | 30 |
| Hybrid DE + coordinate polish | 0.840 | 0.970 | 30 |

### Average search and best-lambda execution times

Times are mean seconds per subset, not totals across the 30 datasets. “Best
AP/ROC run” is the time for one 3WNCROD execution using the lambda vector
selected for that metric. Search time is the recorded end-to-end search
duration. The timing CSVs for FeatureWise2 Pass 5 and FeatureWise3 Pass 4 do
not contain timings for the three Musk subsets, so those means use 27 subsets;
the remaining rows use all 30. These measurements depend on the execution
environment and are not directly comparable to the paper's reported times.

| Implementation / run | Mean search time (s/subset) | One run with best AP lambda (s) | One run with best ROC-AUC lambda (s) | Timed subsets |
|---|---:|---:|---:|---:|
| Reproduction (global lambda) | 308.0676 | 11.5827 | 11.5931 | 30/30 |
| Runtime-optimized (global lambda) | 5.5917 | 0.2904 | 0.2974 | 30/30 |
| FeatureWise (one pass) | 91.9525 | 0.2880 | 0.2993 | 30/30 |
| FeatureWise2 (Pass 5) | 225.1869 | 0.2730 | 0.2660 | 27/30 |
| FeatureWise3 (Pass 4) | 258.7987 | 0.2860 | 0.2910 | 27/30 |
| Optuna TPE (100 trials) | 60.4855 | 0.3260 | 0.3272 | 30/30 |
| Optuna TPE (200 trials) | 96.7902 | 0.2541 | 0.2610 | 30/30 |
| Optuna TPE (400 trials) | 205.0098 | 0.2928 | 0.2781 | 30/30 |
| CMA-ES (100 evaluations) | 47.0043 | 0.2554 | 0.2542 | 30/30 |
| CMA-ES (200 evaluations) | 92.9283 | 0.2525 | 0.2504 | 30/30 |
| CMA-ES (400 evaluations) | 301.8301 | 0.4096 | 0.4081 | 30/30 |
| Hybrid DE + coordinate polish | 300.9546 | 0.2633 | 0.2643 | 30/30 |

The metaheuristic comparison harness is omitted from these all-subset averages:
its saved result is only an H2 smoke test, not a 30-subset benchmark. The
performance means above are computed from the 30-subset result tables; where
the original README table rounds to three decimals, this summary uses the same
precision for consistency.

---

## How to run the experiments

The project is designed for a Python environment with NumPy, SciPy, pandas, scikit-learn, and Matplotlib installed (plus `optuna` for `6_Optimization1`, `cma` for `7_Optimization2`, and `pymoo` for `6_Metaheuristics` and `8_Optimization3`).

### Windows (recommended)

```powershell
py -3 -m pip install numpy pandas scipy scikit-learn matplotlib optuna cma pymoo
py -3 "implementations/1_reproduction/run_reproduction.py"
py -3 "implementations/2_Running Time Optimised/Run_optimised.py"
py -3 "implementations/3_FeatureWise/Run_featurewise.py"
py -3 "implementations/6_Optimization1/Run_optuna.py" ALL --trials 400 --seed 42
py -3 "implementations/7_Optimization2/Run_cmaes.py" ALL --maxfevals 400 --seed 42
py -3 "implementations/8_Optimization3/Run_hybrid.py" ALL
```

### Using the project root entry point

The project root also provides `main.py` as a convenience launcher:

```powershell
py -3 main.py --help
```

At present, the implementation-specific runners under `implementations/` are the canonical entry points. They write their generated comparison tables and charts to the corresponding folder under `result/`.

Before a long benchmark run, verify the Python environment and the required packages. Use a virtual environment when the repository is shared across multiple machines:

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install numpy pandas scipy scikit-learn matplotlib
```

---

## Important notes

- This repository is an evolving research codebase, not a finalized software package.
- The active logic is spread across the `implementations/` directory and the benchmark utilities in `data_loaders/` and `evaluators/`.
- Folder names with spaces require quoted paths when run from a shell.
- Results and tables are stored under `result/` and should be used for comparative analysis and thesis reporting.

---

## Reference context

The project is based on the 3WNCROD anomaly-detection method and its neighborhood-based outlier scoring ideas. The benchmark datasets and result tables are used to compare reproduction quality, optimization gains, and feature-wise search strategies against the original paper baselines.

---

## Recommended starting points

For a new contributor, the best order is:

1. `baseline/` for the original benchmark reference materials
2. `data_loaders/` for loading the dataset subsets
3. `evaluators/` for scoring and metric logic
4. `implementations/1_reproduction/` for the baseline reproduction
5. `implementations/2_Running Time Optimised/` and `implementations/3_FeatureWise/` for the experimental variants

This gives the clearest understanding of the workflow from benchmark setup to result generation.

