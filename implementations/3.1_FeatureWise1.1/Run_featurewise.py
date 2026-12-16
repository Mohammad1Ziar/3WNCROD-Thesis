"""
Feature-wise (per-attribute lambda) benchmark runner for the 3WNCROD algorithm
(Variant 1.1: two-round Global -> FeatureWise search + outlier index export).

Idea under test
---------------
1. **Round 1 (Global Search)**:
   For every selected subset, test a single global ``lambda`` across all
   attributes over {0.1, 0.2, ..., 3.0} (starting at 1.0). Any metric (AP or
   ROC-AUC) that reaches 1.0 stops immediately. Subsets where both metrics
   reach 1.0 (or subsets with no numerical attributes) are set aside.
2. **Round 2 (FeatureWise Search)**:
   For the remaining subsets (and remaining metrics < 1.0), replace the global
   lambda by **one lambda per attribute** (``delta_j = std(c_j) / lambda_j``)
   and run greedy coordinate ascent starting from every lambda equal to 1.0.
   As soon as a metric reaches 1.0, the search for that metric stops.

The algorithm itself is the runtime-optimised 3WNCROD of
``implementations/2_Running Time Optimised`` with the per-attribute divisor
added; it lives in ``wncrod_featurewise.py`` next to this file.

Outputs written to ``result/3.1_FeatureWise1.1/``:

    Table1_Performance_Comparison_<subsets>.csv
        Subset | Best_Lambda_AP | Best_AP | Paper_AP |
                Best_Lambda_ROC | Best_ROC_AUC | Paper_ROC_AUC
    Table2_RunningTime_Comparison_<subsets>.csv
        Subset | Time_Best_AP_sec | Time_Best_ROC_sec |
                Total_Search_Time_sec | Paper_Time_sec
    Outliers_Summary_<subsets>.csv
        Combined detected and missed outliers across all selected subsets
        (with ``dataset_row_index``, ``anomaly_score``, ``score_rank``,
         ``true_label``, ``Status``, ``Metric``, ``Subset``).
    outliers/<subset>_<AP|ROC>_<detected|missed>.csv
        Per-subset detected and missed outlier tables with ``dataset_row_index``.

Run it from the project root and name one or more main datasets or subsets:

    python implementations\\3.1_FeatureWise1.1\\Run_featurewise.py A TH2
    python implementations\\3.1_FeatureWise1.1\\Run_featurewise.py ALL
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

# ---------------------------------------------------------------------------
# project layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset
from data_loaders.criteria import SUBSET_REGISTRY
from evaluators import evaluate_predictions, identify_outliers

# core algorithm of this idea (optimised 3WNCROD + per-attribute lambda)
CORE_PATH = Path(__file__).resolve().with_name("wncrod_featurewise.py")
_CORE_SPEC = importlib.util.spec_from_file_location("wncrod_featurewise", CORE_PATH)
_CORE_MODULE = importlib.util.module_from_spec(_CORE_SPEC)
_CORE_SPEC.loader.exec_module(_CORE_MODULE)
WNCROD_featurewise = _CORE_MODULE.WNCROD_featurewise

# destination of tables and outlier exports
BASE_RESULTS_DIR = PROJECT_ROOT / "result" / "3.1_FeatureWise1.1"
OUTLIERS_DIR = BASE_RESULTS_DIR / "outliers"
BASE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTLIERS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# benchmark constants
# ---------------------------------------------------------------------------
# Search each feature over the extended 0.1–3.0 grid used by this experiment.
DEFAULT_LAMBDAS = [round(x, 1) for x in np.arange(0.1, 3.05, 0.1)]

# Official Paper (Table 6, Table 7, Table 8) results: (Paper_ROC, Paper_AP, Paper_Time)
PAPER_RESULTS = {
    "A1":  (0.732, 0.437, 15.748),
    "A2":  (0.692, 0.427, 19.689),
    "A3":  (0.775, 0.278, 18.799),
    "C1":  (0.990, 0.800, 0.219),
    "C2":  (0.999, 0.993, 0.084),
    "C3":  (0.997, 0.978, 0.467),
    "G1":  (0.987, 0.561, 0.831),
    "G2":  (0.986, 0.543, 0.398),
    "G3":  (0.996, 0.501, 0.393),
    "H1":  (0.989, 0.931, 0.009),
    "H2":  (0.998, 0.973, 0.012),
    "H3":  (0.988, 0.817, 0.011),
    "L1":  (1.000, 1.000, 0.040),
    "L2":  (1.000, 1.000, 0.011),
    "L3":  (1.000, 1.000, 0.013),
    "MA1": (0.893, 0.355, 45.042),
    "MA2": (0.775, 0.073, 61.293),
    "MA3": (0.788, 0.187, 53.314),
    "M1":  (0.985, 0.920, 18.533),
    "M2":  (0.939, 0.898, 26.294),
    "M3":  (0.978, 0.753, 17.812),
    "MU1": (1.000, 1.000, 110.730),
    "MU2": (1.000, 1.000, 93.271),
    "MU3": (1.000, 1.000, 101.388),
    "TH1": (0.985, 0.716, 3.940),
    "TH2": (0.985, 0.761, 6.714),
    "TH3": (0.992, 0.852, 6.941),
    "W1":  (1.000, 1.000, 0.064),
    "W2":  (1.000, 1.000, 0.131),
    "W3":  (0.995, 0.921, 0.061),
}

DATASET_GROUPS = {
    "A": ("A1", "A2", "A3"),
    "C": ("C1", "C2", "C3"),
    "G": ("G1", "G2", "G3"),
    "H": ("H1", "H2", "H3"),
    "L": ("L1", "L2", "L3"),
    "MA": ("MA1", "MA2", "MA3"),
    "M": ("M1", "M2", "M3"),
    "MU": ("MU1", "MU2", "MU3"),
    "TH": ("TH1", "TH2", "TH3"),
    "W": ("W1", "W2", "W3"),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def expand_dataset_arguments(dataset_arguments: list[str]) -> list[str]:
    """Expand main dataset codes into subsets, preserving order and uniqueness."""
    all_subsets = [subset for group in DATASET_GROUPS.values() for subset in group]
    expanded = []
    seen = set()

    for name in dataset_arguments:
        if name == "ALL":
            subsets = all_subsets
        else:
            subsets = DATASET_GROUPS.get(name, (name,))
        for subset in subsets:
            if subset not in seen:
                expanded.append(subset)
                seen.add(subset)

    return expanded


def active_attributes(data: np.ndarray) -> np.ndarray:
    """Indices of the attributes whose radius really depends on lambda.

    A column is *numerical* when all of its values lie in [0, 1]; only then
    Eq. (8) uses a positive radius ``std(c_j) / lambda_j``.  For a nominal
    column (values coded as distinct integers) the radius is 0 whatever
    lambda_j is, and a constant numerical column has ``std = 0`` and therefore
    a radius of 0 as well.  Searching such attributes would be a waste of
    time, so they are left out of the search.
    """
    m = data.shape[1]
    ID = np.all(data <= 1.0, axis=0)
    active = np.zeros(m, dtype=bool)
    if ID.any():
        stds = np.std(data[:, ID], axis=0)
        active[ID] = stds > 0.0
    return np.flatnonzero(active)


def timed_run(data: np.ndarray, X_tem: np.ndarray, lam_vec: np.ndarray):
    """One execution of the algorithm; returns (scores, elapsed seconds)."""
    t0 = time.perf_counter()
    scores = WNCROD_featurewise(data, X_tem, lam_vec)
    return scores, time.perf_counter() - t0


def global_lambda_search(data, X_tem, y, candidates, subset_name):
    """Round 1: Global scalar lambda search for both AP and ROC-AUC.

    Starts at ``lambda = 1.0``, then evaluates the remaining candidates in
    ``candidates``. Stops early as soon as both AP and ROC-AUC reach 1.0.

    Returns
    -------
    dict with keys:
        lam_ap, best_ap, lam_roc, best_roc, n_runs
    """
    m = data.shape[1]
    ordered_candidates = [1.0] + [c for c in candidates if c != 1.0]

    best_ap = -1.0
    best_lam_ap = 1.0
    best_roc = -1.0
    best_lam_roc = 1.0
    n_runs = 0

    for c in ordered_candidates:
        n_runs += 1
        lam_vec = np.full(m, float(c), dtype=float)
        scores = WNCROD_featurewise(data, X_tem, lam_vec)
        metrics = evaluate_predictions(y_true=y, scores=scores, X_tem=X_tem)
        ap_val = metrics["ap"]
        roc_val = metrics["auroc"]

        if best_ap < 1.0 and ap_val > best_ap:
            best_ap = ap_val
            best_lam_ap = float(c)
        if best_roc < 1.0 and roc_val > best_roc:
            best_roc = roc_val
            best_lam_roc = float(c)

        if best_ap >= 1.0 and best_roc >= 1.0:
            break

    print(
        f"      [{subset_name}/Global] {n_runs} run(s) -> "
        f"best AP = {best_ap:.4f} (lambda={best_lam_ap:g}), "
        f"best ROC = {best_roc:.4f} (lambda={best_lam_roc:g})",
        flush=True,
    )
    return {
        "lam_ap": np.full(m, best_lam_ap, dtype=float),
        "best_ap": best_ap,
        "lam_roc": np.full(m, best_lam_roc, dtype=float),
        "best_roc": best_roc,
        "n_runs": n_runs,
    }


def greedy_lambda_search(data, X_tem, y, candidates, metric_key, active,
                         subset_name, metric_label):
    """Greedy coordinate ascent over one lambda per numerical attribute.

    The search always starts from the neutral vector ``lambda_j = 1`` and
    visits the attributes one after the other. For the current attribute every
    candidate is evaluated while the other lambdas stay fixed; the best
    candidate is kept. The search stops once the metric reaches 1.0.

    Returns
    -------
    lam_vec    : (m,) float64   the lambda vector that produced the best metric
    best_value : float          the value of the metric at that vector
    n_runs     : int            number of algorithm executions of this search
    """
    m = data.shape[1]
    lam_vec = np.ones(m, dtype=float)
    counter = {"runs": 0}

    def evaluate(vec):
        counter["runs"] += 1
        scores = WNCROD_featurewise(data, X_tem, vec)
        metrics = evaluate_predictions(y_true=y, scores=scores, X_tem=X_tem)
        return metrics[metric_key]

    best_value = evaluate(lam_vec)
    if best_value >= 1.0:                      # maximum reached at once
        return lam_vec, best_value, counter["runs"]

    for position, j in enumerate(active):
        current = float(lam_vec[j])
        best_c, best_v = current, best_value
        for c in candidates:
            if c == current:
                continue
            trial = lam_vec.copy()
            trial[j] = c
            value = evaluate(trial)
            if value > best_v:
                best_v, best_c = value, c
            if value >= 1.0:                   # maximum reached, stop here
                break
        lam_vec[j] = best_c
        best_value = best_v
        print(f"      [{subset_name}/{metric_label}] attribute {position + 1}/{len(active)} "
              f"(c{j + 1}) -> best {metric_label} = {best_value:.4f}", flush=True)
        if best_value >= 1.0:                  # maximum reached, stop the search
            break
    return lam_vec, best_value, counter["runs"]


def format_lambda_vector(vec, max_items=None) -> str:
    """Compact textual form of a lambda vector, e.g. ``[1.8,1.0,0.9]``."""
    if vec is None:
        return "-"
    values = [f"{v:g}" for v in np.asarray(vec, dtype=float)]
    if max_items is not None and len(values) > max_items:
        return "[" + ",".join(values[:max_items]) + f",...({len(values)} values)]"
    return "[" + ",".join(values) + "]"


def save_subset_outliers(
    sub_name: str,
    metric_label: str,
    y: np.ndarray,
    scores: np.ndarray,
    X_tem: np.ndarray,
) -> tuple[pd.DataFrame, int, int]:
    """Identify and export detected/missed outliers for a subset and metric."""
    df_detected, df_missed = identify_outliers(y_true=y, scores=scores, X_tem=X_tem)

    detected_path = OUTLIERS_DIR / f"{sub_name}_{metric_label}_detected.csv"
    missed_path = OUTLIERS_DIR / f"{sub_name}_{metric_label}_missed.csv"
    df_detected.to_csv(detected_path, index=False)
    df_missed.to_csv(missed_path, index=False)

    df_det_tagged = df_detected.copy()
    df_det_tagged.insert(0, "Subset", sub_name)
    df_det_tagged.insert(1, "Metric", metric_label)
    df_det_tagged.insert(2, "Status", "detected")

    df_mis_tagged = df_missed.copy()
    df_mis_tagged.insert(0, "Subset", sub_name)
    df_mis_tagged.insert(1, "Metric", metric_label)
    df_mis_tagged.insert(2, "Status", "missed")

    combined = pd.concat([df_det_tagged, df_mis_tagged], ignore_index=True)
    return combined, len(df_detected), len(df_missed)


# ---------------------------------------------------------------------------
# main pipeline
# ---------------------------------------------------------------------------
def run_featurewise_pipeline(dataset_names: list[str]) -> None:
    if not dataset_names:
        raise ValueError("Provide at least one subset name.")
    unknown = sorted(set(dataset_names) - PAPER_RESULTS.keys())
    if unknown:
        raise ValueError(f"Unknown subset(s): {', '.join(unknown)}")
    if len(set(dataset_names)) != len(dataset_names):
        raise ValueError("Subset names must not be repeated.")

    print("=" * 95)
    print("Running 3WNCROD+ FeatureWise 1.1 (Two-Round: Global -> FeatureWise + Outlier Export)")
    print(f"Selected subsets: {', '.join(dataset_names)}")
    print(f"Output directory: {BASE_RESULTS_DIR}")
    print(f"Outliers directory: {OUTLIERS_DIR}")
    print(f"Lambda grid: {len(DEFAULT_LAMBDAS)} candidates "
          f"({DEFAULT_LAMBDAS[0]} ... {DEFAULT_LAMBDAS[-1]})")
    print("Round 1: Global lambda search on all selected subsets (subsets reaching 1.0 are set aside).")
    print("Round 2: FeatureWise coordinate search on remaining subsets (starts from lambda=1.0).")
    print("All 30 subsets will appear in the tables; unselected run results stay blank.")
    print("=" * 95)

    selected_subsets = set(dataset_names)
    subset_results = {}
    remaining_subsets = []
    set_aside_names = []

    # ----------------------------------------------------------------------
    # ROUND 1: Global Search across all selected subsets
    # ----------------------------------------------------------------------
    print("\n" + "-" * 95)
    print("ROUND 1: GLOBAL LAMBDA SEARCH")
    print("-" * 95)

    for sub_name in PAPER_RESULTS:
        if sub_name not in selected_subsets:
            continue

        paper_auc, paper_ap, _ = PAPER_RESULTS[sub_name]
        print(f"\n  > [{sub_name}] loading data ...", flush=True)

        try:
            _, y, X_tem = load_subset(sub_name, validate=False)
            mat_file = SUBSET_REGISTRY[sub_name]["mat_file"]
            mat_path = PROJECT_ROOT / "baseline" / "datasets" / mat_file
            data_raw = scipy.io.loadmat(str(mat_path))["trandata"][:, :-1].astype(float)
            active = active_attributes(data_raw)

            if active.size == 0:
                lam_vec = np.ones(data_raw.shape[1], dtype=float)
                scores, elapsed = timed_run(data_raw, X_tem, lam_vec)
                metrics = evaluate_predictions(y_true=y, scores=scores, X_tem=X_tem)
                best_ap, best_auc = metrics["ap"], metrics["auroc"]

                df_out_ap, det_ap, mis_ap = save_subset_outliers(
                    sub_name, "AP", y, scores, X_tem)
                df_out_roc, det_roc, mis_roc = save_subset_outliers(
                    sub_name, "ROC", y, scores, X_tem)

                subset_results[sub_name] = {
                    "best_lam_ap": "-",
                    "best_ap": best_ap,
                    "best_lam_auc": "-",
                    "best_auc": best_auc,
                    "time_best_ap": elapsed,
                    "time_best_roc": elapsed,
                    "total_search_time": elapsed,
                    "outlier_frames": [df_out_ap, df_out_roc],
                }
                set_aside_names.append(sub_name)
                print(f"  SET ASIDE [{sub_name}] lambda-independent (no numerical attribute)")
                print(f"      AP = {best_ap:.4f} (Paper: {paper_ap:.3f}) | "
                      f"ROC = {best_auc:.4f} (Paper: {paper_auc:.3f}) | "
                      f"Outliers AP({det_ap}/{det_ap + mis_ap}) ROC({det_roc}/{det_roc + mis_roc})")
            else:
                t_r1 = time.perf_counter()
                g_res = global_lambda_search(data_raw, X_tem, y, DEFAULT_LAMBDAS, sub_name)
                r1_elapsed = time.perf_counter() - t_r1

                need_ap = g_res["best_ap"] < 1.0
                need_roc = g_res["best_roc"] < 1.0

                if not need_ap and not need_roc:
                    scores_ap, time_best_ap = timed_run(data_raw, X_tem, g_res["lam_ap"])
                    scores_roc, time_best_roc = timed_run(data_raw, X_tem, g_res["lam_roc"])
                    total_search_time = time.perf_counter() - t_r1

                    metrics_ap = evaluate_predictions(y_true=y, scores=scores_ap, X_tem=X_tem)
                    metrics_roc = evaluate_predictions(y_true=y, scores=scores_roc, X_tem=X_tem)
                    best_ap, best_auc = metrics_ap["ap"], metrics_roc["auroc"]

                    df_out_ap, det_ap, mis_ap = save_subset_outliers(
                        sub_name, "AP", y, scores_ap, X_tem)
                    df_out_roc, det_roc, mis_roc = save_subset_outliers(
                        sub_name, "ROC", y, scores_roc, X_tem)

                    subset_results[sub_name] = {
                        "best_lam_ap": format_lambda_vector(g_res["lam_ap"]),
                        "best_ap": best_ap,
                        "best_lam_auc": format_lambda_vector(g_res["lam_roc"]),
                        "best_auc": best_auc,
                        "time_best_ap": time_best_ap,
                        "time_best_roc": time_best_roc,
                        "total_search_time": total_search_time,
                        "outlier_frames": [df_out_ap, df_out_roc],
                    }
                    set_aside_names.append(sub_name)
                    print(f"  SET ASIDE [{sub_name}] reached 1.0 in Round 1 (Global Search, {g_res['n_runs']} runs)")
                    print(f"      Best AP  = {best_ap:.4f} (Paper: {paper_ap:.3f})  "
                          f"| Best ROC = {best_auc:.4f} (Paper: {paper_auc:.3f})  "
                          f"| search {total_search_time:.2f}s")
                    print(f"      Outliers (AP):  {det_ap} detected, {mis_ap} missed | "
                          f"(ROC): {det_roc} detected, {mis_roc} missed")
                else:
                    remaining_subsets.append((sub_name, data_raw, y, X_tem, active, g_res, r1_elapsed))
                    ap_status = "DONE(1.0)" if not need_ap else f"{g_res['best_ap']:.4f}"
                    roc_status = "DONE(1.0)" if not need_roc else f"{g_res['best_roc']:.4f}"
                    print(f"  QUEUED [{sub_name}] for Round 2 (FeatureWise) "
                          f"[AP={ap_status}, ROC={roc_status}]")

        except Exception as exc:
            print(f"  FAILED [{sub_name}] in Round 1: {type(exc).__name__}: {exc}")
            subset_results[sub_name] = {
                "best_lam_ap": "-",
                "best_ap": float("nan"),
                "best_lam_auc": "-",
                "best_auc": float("nan"),
                "time_best_ap": float("nan"),
                "time_best_roc": float("nan"),
                "total_search_time": float("nan"),
                "outlier_frames": [],
            }

    print("\n" + "-" * 95)
    print(f"ROUND 1 SUMMARY: {len(set_aside_names)} subset(s) set aside "
          f"({', '.join(set_aside_names) if set_aside_names else 'none'}); "
          f"{len(remaining_subsets)} subset(s) remaining for Round 2 "
          f"({', '.join(item[0] for item in remaining_subsets) if remaining_subsets else 'none'}).")
    print("-" * 95)

    # ----------------------------------------------------------------------
    # ROUND 2: FeatureWise Search on remaining subsets
    # ----------------------------------------------------------------------
    if remaining_subsets:
        print("\n" + "-" * 95)
        print("ROUND 2: FEATUREWISE SEARCH ON REMAINING SUBSETS")
        print("-" * 95)

    for sub_name, data_raw, y, X_tem, active, g_res, r1_elapsed in remaining_subsets:
        paper_auc, paper_ap, _ = PAPER_RESULTS[sub_name]
        print(f"\n  > [{sub_name}] starting Round 2 FeatureWise search ...", flush=True)

        try:
            t_r2 = time.perf_counter()

            if g_res["best_ap"] >= 1.0:
                lam_ap = g_res["lam_ap"]
                runs_ap = 0
                print(f"      [{sub_name}/AP] skipped (already reached 1.0 in Round 1)", flush=True)
            else:
                lam_ap, _, runs_ap = greedy_lambda_search(
                    data_raw, X_tem, y, DEFAULT_LAMBDAS, "ap", active,
                    sub_name, "AP")

            if g_res["best_roc"] >= 1.0:
                lam_roc = g_res["lam_roc"]
                runs_roc = 0
                print(f"      [{sub_name}/ROC] skipped (already reached 1.0 in Round 1)", flush=True)
            else:
                lam_roc, _, runs_roc = greedy_lambda_search(
                    data_raw, X_tem, y, DEFAULT_LAMBDAS, "auroc", active,
                    sub_name, "ROC")

            scores_ap, time_best_ap = timed_run(data_raw, X_tem, lam_ap)
            scores_roc, time_best_roc = timed_run(data_raw, X_tem, lam_roc)
            total_search_time = r1_elapsed + (time.perf_counter() - t_r2)
            n_runs = g_res["n_runs"] + runs_ap + runs_roc + 2

            metrics_ap = evaluate_predictions(y_true=y, scores=scores_ap, X_tem=X_tem)
            metrics_roc = evaluate_predictions(y_true=y, scores=scores_roc, X_tem=X_tem)
            best_ap, best_auc = metrics_ap["ap"], metrics_roc["auroc"]

            df_out_ap, det_ap, mis_ap = save_subset_outliers(
                sub_name, "AP", y, scores_ap, X_tem)
            df_out_roc, det_roc, mis_roc = save_subset_outliers(
                sub_name, "ROC", y, scores_roc, X_tem)

            subset_results[sub_name] = {
                "best_lam_ap": format_lambda_vector(lam_ap),
                "best_ap": best_ap,
                "best_lam_auc": format_lambda_vector(lam_roc),
                "best_auc": best_auc,
                "time_best_ap": time_best_ap,
                "time_best_roc": time_best_roc,
                "total_search_time": total_search_time,
                "outlier_frames": [df_out_ap, df_out_roc],
            }

            print(f"  OK [{sub_name}] {len(active)} numerical attribute(s) tuned, {n_runs} total runs")
            print(f"      Best AP  = {best_ap:.4f} (Paper: {paper_ap:.3f})  "
                  f"| Best ROC = {best_auc:.4f} (Paper: {paper_auc:.3f})  "
                  f"| search {total_search_time:.2f}s")
            print(f"      Outliers (AP):  {det_ap} detected, {mis_ap} missed | "
                  f"(ROC): {det_roc} detected, {mis_roc} missed")

        except Exception as exc:
            print(f"  FAILED [{sub_name}] in Round 2: {type(exc).__name__}: {exc}")
            subset_results[sub_name] = {
                "best_lam_ap": "-",
                "best_ap": float("nan"),
                "best_lam_auc": "-",
                "best_auc": float("nan"),
                "time_best_ap": float("nan"),
                "time_best_roc": float("nan"),
                "total_search_time": float("nan"),
                "outlier_frames": [],
            }

    # ----------------------------------------------------------------------
    # assemble Table 1, Table 2, and Outlier frames in canonical order
    # ----------------------------------------------------------------------
    table1_rows = []
    table2_rows = []
    outlier_frames = []

    for sub_name in PAPER_RESULTS:
        paper_auc, paper_ap, paper_time = PAPER_RESULTS[sub_name]
        if sub_name not in selected_subsets:
            table1_rows.append({
                "Subset": sub_name,
                "Best_Lambda_AP": "",
                "Best_AP": float("nan"),
                "Paper_AP": float(paper_ap),
                "Best_Lambda_ROC": "",
                "Best_ROC_AUC": float("nan"),
                "Paper_ROC_AUC": float(paper_auc),
            })
            table2_rows.append({
                "Subset": sub_name,
                "Time_Best_AP_sec": float("nan"),
                "Time_Best_ROC_sec": float("nan"),
                "Total_Search_Time_sec": float("nan"),
                "Paper_Time_sec": float(paper_time),
            })
            continue

        res = subset_results[sub_name]
        table1_rows.append({
            "Subset": sub_name,
            "Best_Lambda_AP": str(res["best_lam_ap"]),
            "Best_AP": float(res["best_ap"]),
            "Paper_AP": float(paper_ap),
            "Best_Lambda_ROC": str(res["best_lam_auc"]),
            "Best_ROC_AUC": float(res["best_auc"]),
            "Paper_ROC_AUC": float(paper_auc),
        })
        table2_rows.append({
            "Subset": sub_name,
            "Time_Best_AP_sec": float(res["time_best_ap"]),
            "Time_Best_ROC_sec": float(res["time_best_roc"]),
            "Total_Search_Time_sec": float(res["total_search_time"]),
            "Paper_Time_sec": float(paper_time),
        })
        outlier_frames.extend(res["outlier_frames"])

    # ----------------------------------------------------------------------
    # tables + Average row + Outliers Summary
    # ----------------------------------------------------------------------
    df_table1 = pd.DataFrame(table1_rows)
    df_table2 = pd.DataFrame(table2_rows)

    avg_row_t1 = pd.DataFrame([{
        "Subset": "Average",
        "Best_Lambda_AP": "",
        "Best_AP": df_table1["Best_AP"].mean(),
        "Paper_AP": df_table1["Paper_AP"].mean(),
        "Best_Lambda_ROC": "",
        "Best_ROC_AUC": df_table1["Best_ROC_AUC"].mean(),
        "Paper_ROC_AUC": df_table1["Paper_ROC_AUC"].mean(),
    }])
    df_table1_final = pd.concat([df_table1, avg_row_t1], ignore_index=True)

    avg_row_t2 = pd.DataFrame([{
        "Subset": "Average",
        "Time_Best_AP_sec": df_table2["Time_Best_AP_sec"].mean(),
        "Time_Best_ROC_sec": df_table2["Time_Best_ROC_sec"].mean(),
        "Total_Search_Time_sec": df_table2["Total_Search_Time_sec"].mean(),
        "Paper_Time_sec": df_table2["Paper_Time_sec"].mean(),
    }])
    df_table2_final = pd.concat([df_table2, avg_row_t2], ignore_index=True)

    output_suffix = "_".join(dataset_names)
    table1_csv_path = BASE_RESULTS_DIR / f"Table1_Performance_Comparison_{output_suffix}.csv"
    table2_csv_path = BASE_RESULTS_DIR / f"Table2_RunningTime_Comparison_{output_suffix}.csv"
    outliers_summary_path = BASE_RESULTS_DIR / f"Outliers_Summary_{output_suffix}.csv"

    df_table1_export = df_table1_final.copy()
    for col in ["Best_AP", "Paper_AP", "Best_ROC_AUC", "Paper_ROC_AUC"]:
        df_table1_export[col] = df_table1_export[col].apply(
            lambda v: f"{v:.3f}" if pd.notnull(v) else "")

    df_table2_export = df_table2_final.copy()
    for col in ["Time_Best_AP_sec", "Time_Best_ROC_sec",
                "Total_Search_Time_sec", "Paper_Time_sec"]:
        df_table2_export[col] = df_table2_export[col].apply(
            lambda v: f"{v:.4f}" if pd.notnull(v) else "")

    df_table1_export.to_csv(table1_csv_path, index=False, na_rep="")
    df_table2_export.to_csv(table2_csv_path, index=False, na_rep="")

    if outlier_frames:
        df_outliers_summary = pd.concat(outlier_frames, ignore_index=True)
    else:
        df_outliers_summary = pd.DataFrame(
            columns=["Subset", "Metric", "Status", "dataset_row_index",
                     "anomaly_score", "score_rank", "true_label"]
        )
    df_outliers_summary.to_csv(outliers_summary_path, index=False)

    # ---- console report (lambda vectors shortened for readability) ---------
    shown_t1 = df_table1_export.copy()
    for col in ["Best_Lambda_AP", "Best_Lambda_ROC"]:
        shown_t1[col] = shown_t1[col].apply(
            lambda v: v if not v or v == "-" else format_lambda_vector(
                [float(x) for x in v.strip("[]").split(",")], max_items=8))

    print("\n" + "=" * 95)
    print("TABLE 1: PERFORMANCE COMPARISON (3WNCROD+ FeatureWise 1.1)")
    print("=" * 95)
    print(shown_t1.to_string(index=False))

    print("\n" + "=" * 95)
    print("TABLE 2: RUNNING TIME COMPARISON (Seconds)")
    print("=" * 95)
    print(df_table2_export.to_string(index=False))

    print("\n" + "=" * 95)
    print("FeatureWise 1.1 run completed.")
    print(f"Tables saved to:\n  - {table1_csv_path}\n  - {table2_csv_path}")
    print(f"Outliers summary saved to:\n  - {outliers_summary_path}")
    print(f"Per-subset outlier files saved under:\n  - {OUTLIERS_DIR}")
    print("   (the CSV files hold the complete lambda vector of every subset;")
    print("    the console print above shortens it to the first 8 values)")
    print("=" * 95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the FeatureWise 1.1 lambda search and export detected/missed outliers."
    )
    parser.add_argument(
        "datasets",
        nargs="+",
        type=str.upper,
        choices=sorted(set(PAPER_RESULTS) | set(DATASET_GROUPS) | {"ALL"}),
        metavar="DATASET",
        help="Main dataset codes, subset names, or ALL; for example A TH2.",
    )
    run_featurewise_pipeline(expand_dataset_arguments(parser.parse_args().datasets))
