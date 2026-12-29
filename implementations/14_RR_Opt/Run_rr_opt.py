"""Hybrid Memetic (pymoo Global + Coordinate Polish) runner with R3 Adaptive Radii.

Combines:
    - R3 (11_Robust Radius3): Inflation-gated MAD scale estimator (tau=3.0)
    - Optimization3 (8_Optimization3): Two-phase Hybrid Memetic lambda_j search
      (Phase 1: continuous DE/CMA-ES via pymoo; Phase 2: 0.1-grid polish)

Shared ``data_loaders`` and ``evaluators`` are used throughout. Each metric
(AP and ROC-AUC) stops independently as soon as it reaches 1.0.

Default output directory: ``result/14_RR_Opt``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from pymoo.algorithms.soo.nonconvex.cmaes import CMAES
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

# ---------------------------------------------------------------------------
# CONFIGURATION: Key Hyperparameters
# ---------------------------------------------------------------------------
DEFAULT_GLOBAL_ALGO = "DE"
DEFAULT_GLOBAL_EVALS = 300
DEFAULT_POLISH_PASSES = 2
DEFAULT_SEED = 42
DEFAULT_TAU = 3.0
DEFAULT_ALPHA = 0.05
DEFAULT_GATE_MODE = "gated"

LAMBDA_MIN = 0.1
LAMBDA_MAX = 3.0
LAMBDA_GRID = np.round(np.arange(LAMBDA_MIN, LAMBDA_MAX + 0.05, 0.1), 2)

# ---------------------------------------------------------------------------
# Project Layout & Imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset
from evaluators import evaluate_predictions

CORE_PATH = Path(__file__).resolve().with_name("wncrod_rr_opt.py")
_CORE_SPEC = importlib.util.spec_from_file_location("wncrod_rr_opt", CORE_PATH)
if _CORE_SPEC is None or _CORE_SPEC.loader is None:
    raise ImportError(f"Cannot load wncrod_rr_opt from {CORE_PATH}")
_CORE_MODULE = importlib.util.module_from_spec(_CORE_SPEC)
sys.modules[_CORE_SPEC.name] = _CORE_MODULE
_CORE_SPEC.loader.exec_module(_CORE_MODULE)
WNCROD_rr_opt = _CORE_MODULE.WNCROD_rr_opt
compute_adaptive_scales = _CORE_MODULE.compute_adaptive_scales

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "result" / "14_RR_Opt"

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
# Helpers
# ---------------------------------------------------------------------------
def expand_dataset_arguments(dataset_arguments: Sequence[str]) -> List[str]:
    """Expand main dataset codes (A, C, etc.) into individual subsets."""
    all_subsets = [subset for group in DATASET_GROUPS.values() for subset in group]
    expanded: List[str] = []
    seen = set()

    for name in dataset_arguments:
        subsets = all_subsets if name == "ALL" else DATASET_GROUPS.get(name, (name,))
        for subset in subsets:
            if subset not in seen:
                expanded.append(subset)
                seen.add(subset)

    return expanded


def active_attributes_from_scales(numeric_mask: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Return indices of numerical attributes whose adaptive scale > 0."""
    active = np.asarray(numeric_mask, dtype=bool) & (np.asarray(scales, dtype=np.float64) > 0.0)
    return np.flatnonzero(active)


def snap_to_grid(vec: np.ndarray) -> np.ndarray:
    """Snap continuous lambda values to the nearest 0.1-step grid point."""
    x = np.clip(np.asarray(vec, dtype=float), LAMBDA_MIN, LAMBDA_MAX)
    idx = np.clip(np.rint((x - LAMBDA_MIN) / 0.1), 0, len(LAMBDA_GRID) - 1).astype(int)
    return LAMBDA_GRID[idx]


def timed_run(
    data: np.ndarray,
    X_tem: np.ndarray,
    lam_vec: np.ndarray,
    scales: np.ndarray,
):
    """Execute WNCROD_rr_opt once using precomputed R3 scales."""
    t0 = time.perf_counter()
    scores = WNCROD_rr_opt(
        data,
        X_tem,
        lam_vec,
        precomputed_scales=scales,
    )
    return scores, time.perf_counter() - t0


def format_lambda_vector(vec, max_items=None) -> str:
    """Format lambda vector cleanly for CSV and console output."""
    if vec is None:
        return "-"
    values = [f"{v:g}" for v in np.asarray(vec, dtype=float)]
    if max_items is not None and len(values) > max_items:
        return "[" + ",".join(values[:max_items]) + f",...({len(values)} values)]"
    return "[" + ",".join(values) + "]"


def _scale_diagnostics(scale_result: Any) -> Dict[str, Any]:
    """Summarize R3 adaptive gating counts and inflation ratios."""
    numeric_mask = np.asarray(scale_result.numeric_mask, dtype=bool)
    sources = tuple(scale_result.sources)
    source_counts = Counter(sources)
    numeric_count = len(sources)
    gated_count = sum(
        count
        for source, count in source_counts.items()
        if source not in ("std", "zero")
    )
    ratios = np.asarray(scale_result.inflation_ratios, dtype=np.float64)[numeric_mask]
    return {
        "Numeric_Features": numeric_count,
        "Std_Kept_Sources": int(source_counts.get("std", 0)),
        "Gated_MAD_Sources": int(source_counts.get("gated_mad", 0)),
        "Gated_IQR_Sources": int(source_counts.get("gated_iqr", 0)),
        "Gated_Winsor_Sources": int(source_counts.get("gated_winsorized_std", 0)),
        "Shrinkage_Sources": int(source_counts.get("shrinkage", 0)),
        "Zero_Sources": int(source_counts.get("zero", 0)),
        "Gated_Total_Count": int(gated_count),
        "Inflation_Ratio_Max": float(np.max(ratios)) if ratios.size else np.nan,
    }


def _resolve_output_dir(raw_output_dir: str | Path | None) -> Path:
    """Resolve an output path without creating it."""
    if raw_output_dir is None:
        return DEFAULT_RESULTS_DIR
    path = Path(raw_output_dir).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


# ---------------------------------------------------------------------------
# Pymoo Problem Definition
# ---------------------------------------------------------------------------
class _WNCRODAdaptiveProblem(ElementwiseProblem):
    """Continuous single-objective pymoo problem for R3 + feature-wise lambda search."""

    def __init__(
        self,
        data: np.ndarray,
        X_tem: np.ndarray,
        y: np.ndarray,
        scales: np.ndarray,
        metric_key: str,
        active: np.ndarray,
        subset_name: str,
        metric_label: str,
        max_evals: int,
    ):
        self._X_data = data
        self._X_tem = X_tem
        self._y = y
        self._scales = scales
        self._metric_key = metric_key
        self._active = active
        self._m_total = data.shape[1]
        self._subset_name = subset_name
        self._metric_label = metric_label
        self._max_evals = max_evals

        self.eval_count = 0
        self.best_score = -1.0
        self.best_active_vec = np.ones(len(active), dtype=float)

        super().__init__(
            n_var=len(active),
            n_obj=1,
            xl=np.full(len(active), LAMBDA_MIN, dtype=float),
            xu=np.full(len(active), LAMBDA_MAX, dtype=float),
        )

    def _evaluate(self, x, out, *args, **kwargs):
        if self.best_score >= 1.0 or self.eval_count >= self._max_evals:
            out["F"] = -self.best_score
            return

        self.eval_count += 1
        full_vec = np.ones(self._m_total, dtype=float)
        full_vec[self._active] = np.clip(x, LAMBDA_MIN, LAMBDA_MAX)

        scores = WNCROD_rr_opt(
            self._X_data,
            self._X_tem,
            full_vec,
            precomputed_scales=self._scales,
        )
        metrics = evaluate_predictions(y_true=self._y, scores=scores, X_tem=self._X_tem)
        val = float(metrics[self._metric_key])

        if val > self.best_score:
            self.best_score = val
            self.best_active_vec = np.clip(x, LAMBDA_MIN, LAMBDA_MAX).copy()
            print(
                f"      [{self._subset_name}/{self._metric_label}] Phase 1 Eval "
                f"{self.eval_count:3d}/{self._max_evals} -> New Best = {val:.4f}",
                flush=True,
            )

        out["F"] = -val


# ---------------------------------------------------------------------------
# Hybrid Memetic Search Routine
# ---------------------------------------------------------------------------
def hybrid_lambda_search(
    data: np.ndarray,
    X_tem: np.ndarray,
    y: np.ndarray,
    scales: np.ndarray,
    metric_key: str,
    active: np.ndarray,
    subset_name: str,
    metric_label: str,
    global_algo: str = DEFAULT_GLOBAL_ALGO,
    global_evals: int = DEFAULT_GLOBAL_EVALS,
    polish_passes: int = DEFAULT_POLISH_PASSES,
    seed: int = DEFAULT_SEED,
):
    """Two-phase Hybrid Memetic optimization with early stopping at 1.0."""
    m = data.shape[1]
    d = len(active)
    total_evals = 0

    def eval_full(full_vec: np.ndarray) -> float:
        nonlocal total_evals
        total_evals += 1
        scores = WNCROD_rr_opt(
            data,
            X_tem,
            full_vec,
            precomputed_scales=scales,
        )
        metrics = evaluate_predictions(y_true=y, scores=scores, X_tem=X_tem)
        return float(metrics[metric_key])

    # 0. Evaluate neutral all-ones baseline first (equivalent to R3 with lambda=1)
    base_vec = np.ones(m, dtype=float)
    base_score = eval_full(base_vec)
    print(
        f"      [{subset_name}/{metric_label}] R3 Baseline (all-1s) = {base_score:.4f}",
        flush=True,
    )
    if base_score >= 1.0:
        return base_vec, base_score, total_evals, True

    # 1. Phase 1: Continuous Global Exploration with pymoo
    problem = _WNCRODAdaptiveProblem(
        data=data,
        X_tem=X_tem,
        y=y,
        scales=scales,
        metric_key=metric_key,
        active=active,
        subset_name=subset_name,
        metric_label=metric_label,
        max_evals=global_evals,
    )

    if global_algo == "CMAES":
        pop_size = max(8, 4 + int(3 * np.log(max(d, 2))))
        algorithm = CMAES(
            x0=np.ones(d, dtype=float),
            sigma=0.5,
            pop_size=pop_size,
            tolfun=0.0,
            tolx=0.0,
            restarts=0,
        )
    else:
        pop_size = max(12, min(40, 4 * d))
        algorithm = DE(
            pop_size=pop_size,
            variant="DE/rand/1/bin",
            F=0.7,
            CR=0.9,
        )

    termination = get_termination("n_eval", global_evals)
    minimize(problem, algorithm, termination, seed=seed, verbose=False)
    total_evals += problem.eval_count

    if problem.best_score >= 1.0:
        best_vec = np.ones(m, dtype=float)
        best_vec[active] = snap_to_grid(problem.best_active_vec)
        snapped_score = eval_full(best_vec)
        if snapped_score >= 1.0:
            return best_vec, snapped_score, total_evals, True
        cur_vec = best_vec
        cur_best = snapped_score
    else:
        snapped_active = snap_to_grid(problem.best_active_vec)
        snapped_vec = np.ones(m, dtype=float)
        snapped_vec[active] = snapped_active
        snapped_score = eval_full(snapped_vec)

        if snapped_score >= base_score:
            cur_vec = snapped_vec
            cur_best = snapped_score
        else:
            cur_vec = base_vec
            cur_best = base_score

    print(
        f"      [{subset_name}/{metric_label}] Phase 1 Complete -> "
        f"Snapped Best = {cur_best:.4f} (starting Phase 2 polish)",
        flush=True,
    )

    # 2. Phase 2: Local Exploitation (Coordinate Polish on 0.1 grid)
    no_improve_streak = 0
    for p in range(1, polish_passes + 1):
        improved_in_pass = False
        for pos, j in enumerate(active):
            current_val = float(cur_vec[j])
            best_c, best_v = current_val, cur_best

            for c in LAMBDA_GRID:
                if abs(c - current_val) < 1e-9:
                    continue
                trial_vec = cur_vec.copy()
                trial_vec[j] = float(c)
                val = eval_full(trial_vec)
                if val > best_v:
                    best_v, best_c = val, float(c)
                if val >= 1.0:
                    break

            if best_v > cur_best:
                cur_vec[j] = best_c
                cur_best = best_v
                improved_in_pass = True
                no_improve_streak = 0
                print(
                    f"      [{subset_name}/{metric_label}] Polish P{p} attr {pos + 1}/{d} "
                    f"(c{j + 1}) -> New Best = {cur_best:.4f}",
                    flush=True,
                )
            else:
                no_improve_streak += 1

            if cur_best >= 1.0:
                print(
                    f"      [{subset_name}/{metric_label}] Perfect score 1.0 reached! Stopping early.",
                    flush=True,
                )
                return cur_vec, cur_best, total_evals, True

            if no_improve_streak >= d:
                print(
                    f"      [{subset_name}/{metric_label}] Converged (no improvement over {d} attrs).",
                    flush=True,
                )
                return cur_vec, cur_best, total_evals, False

        if not improved_in_pass:
            break

    return cur_vec, cur_best, total_evals, cur_best >= 1.0


# ---------------------------------------------------------------------------
# Main Benchmark Pipeline
# ---------------------------------------------------------------------------
def run_rr_opt_pipeline(
    dataset_names: List[str],
    global_algo: str = DEFAULT_GLOBAL_ALGO,
    global_evals: int = DEFAULT_GLOBAL_EVALS,
    polish_passes: int = DEFAULT_POLISH_PASSES,
    seed: int = DEFAULT_SEED,
    tau: float = DEFAULT_TAU,
    alpha: float = DEFAULT_ALPHA,
    gate_mode: str = DEFAULT_GATE_MODE,
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run R3 + Hybrid Memetic Optimization3 benchmark and export artifacts."""
    if not dataset_names:
        raise ValueError("Provide at least one subset name.")
    unknown = sorted(set(dataset_names) - PAPER_RESULTS.keys())
    if unknown:
        raise ValueError(f"Unknown subset(s): {', '.join(unknown)}")
    if len(set(dataset_names)) != len(dataset_names):
        raise ValueError("Subset names must not be repeated.")

    out_dir = _resolve_output_dir(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 95)
    print(f"Running 3WNCROD + R3 (Inflation-Gated MAD) + Hybrid Memetic ({global_algo} & Polish)")
    print(f"Selected subsets  : {', '.join(dataset_names)}")
    print(f"Output directory  : {out_dir}")
    print(f"R3 Scale Params   : gate_mode={gate_mode}, tau={tau}, alpha={alpha}")
    print(f"Phase 1 Global    : {global_algo} ({global_evals} evals, continuous)")
    print(f"Phase 2 Polish    : Coordinate Ascent (max {polish_passes} passes on 0.1 grid)")
    print(f"Random Seed       : {seed}")
    print("=" * 95)

    table1_rows: List[Dict[str, Any]] = []
    table2_rows: List[Dict[str, Any]] = []
    diagnostics_rows: List[Dict[str, Any]] = []

    for sub_name in PAPER_RESULTS.keys():
        paper_auc, paper_ap, paper_time = PAPER_RESULTS[sub_name]

        if sub_name not in dataset_names:
            table1_rows.append(
                {
                    "Subset": sub_name,
                    "Best_Lambda_AP": "",
                    "Best_AP": float("nan"),
                    "Paper_AP": float(paper_ap),
                    "Best_Lambda_ROC": "",
                    "Best_ROC_AUC": float("nan"),
                    "Paper_ROC_AUC": float(paper_auc),
                    "AP_Reached_One": False,
                    "ROC_Reached_One": False,
                }
            )
            table2_rows.append(
                {
                    "Subset": sub_name,
                    "Time_Best_AP_sec": float("nan"),
                    "Time_Best_ROC_sec": float("nan"),
                    "Total_Search_Time_sec": float("nan"),
                    "Paper_Time_sec": float(paper_time),
                    "Total_Evals": 0,
                }
            )
            continue

        print(f"\n  > [{sub_name}] loading data via data_loaders ...", flush=True)

        try:
            X, y, X_tem = load_subset(sub_name, validate=False)
            scale_result = compute_adaptive_scales(
                X,
                tau=tau,
                alpha=alpha,
                gate_mode=gate_mode,  # type: ignore[arg-type]
            )
            scales = np.asarray(scale_result.scales, dtype=np.float64)
            diagnostics_rows.append(
                {"Subset": sub_name, **_scale_diagnostics(scale_result)}
            )
            active = active_attributes_from_scales(scale_result.numeric_mask, scales)

            if active.size == 0:
                lam_vec = np.ones(X.shape[1], dtype=float)
                scores, elapsed = timed_run(X, X_tem, lam_vec, scales)
                metrics = evaluate_predictions(y_true=y, scores=scores, X_tem=X_tem, elapsed_time=elapsed)
                best_ap, best_auc = float(metrics["ap"]), float(metrics["auroc"])
                best_lam_ap = best_lam_auc = "-"
                time_best_ap = time_best_roc = total_search_time = elapsed
                total_evals = 1
                ap_one = best_ap >= 1.0
                roc_one = best_auc >= 1.0
                note = "nominal attributes only (no active continuous features)"
            else:
                t_start = time.perf_counter()

                lam_ap, _, runs_ap, ap_one = hybrid_lambda_search(
                    X, X_tem, y, scales, "ap", active, sub_name, "AP",
                    global_algo=global_algo, global_evals=global_evals,
                    polish_passes=polish_passes, seed=seed,
                )
                lam_roc, _, runs_roc, roc_one = hybrid_lambda_search(
                    X, X_tem, y, scales, "auroc", active, sub_name, "ROC",
                    global_algo=global_algo, global_evals=global_evals,
                    polish_passes=polish_passes, seed=seed,
                )

                scores_ap, time_best_ap = timed_run(X, X_tem, lam_ap, scales)
                scores_roc, time_best_roc = timed_run(X, X_tem, lam_roc, scales)

                total_search_time = time.perf_counter() - t_start
                metrics_ap = evaluate_predictions(y_true=y, scores=scores_ap, X_tem=X_tem)
                metrics_roc = evaluate_predictions(y_true=y, scores=scores_roc, X_tem=X_tem)

                best_ap, best_auc = float(metrics_ap["ap"]), float(metrics_roc["auroc"])
                best_lam_ap = format_lambda_vector(lam_ap)
                best_lam_auc = format_lambda_vector(lam_roc)
                total_evals = runs_ap + runs_roc
                note = f"{len(active)} active attributes, {total_evals} evaluations total"

            print(f"  OK [{sub_name}] {note}")
            print(
                f"      Best AP  = {best_ap:.4f} (Paper: {paper_ap:.3f}, stop={ap_one})  "
                f"| Best ROC = {best_auc:.4f} (Paper: {paper_auc:.3f}, stop={roc_one})  "
                f"| Search Time = {total_search_time:.2f}s"
            )

        except Exception as exc:
            print(f"  FAILED [{sub_name}]: {type(exc).__name__}: {exc}")
            best_ap = best_auc = float("nan")
            best_lam_ap = best_lam_auc = "-"
            time_best_ap = time_best_roc = total_search_time = float("nan")
            total_evals = 0
            ap_one = roc_one = False

        table1_rows.append(
            {
                "Subset": sub_name,
                "Best_Lambda_AP": str(best_lam_ap),
                "Best_AP": float(best_ap),
                "Paper_AP": float(paper_ap),
                "Best_Lambda_ROC": str(best_lam_auc),
                "Best_ROC_AUC": float(best_auc),
                "Paper_ROC_AUC": float(paper_auc),
                "AP_Reached_One": bool(ap_one),
                "ROC_Reached_One": bool(roc_one),
            }
        )
        table2_rows.append(
            {
                "Subset": sub_name,
                "Time_Best_AP_sec": float(time_best_ap),
                "Time_Best_ROC_sec": float(time_best_roc),
                "Total_Search_Time_sec": float(total_search_time),
                "Paper_Time_sec": float(paper_time),
                "Total_Evals": int(total_evals),
            }
        )

    df_table1 = pd.DataFrame(table1_rows)
    df_table2 = pd.DataFrame(table2_rows)
    df_diag = pd.DataFrame(diagnostics_rows)

    avg_row_t1 = pd.DataFrame(
        [
            {
                "Subset": "Average",
                "Best_Lambda_AP": "",
                "Best_AP": df_table1["Best_AP"].mean(),
                "Paper_AP": df_table1["Paper_AP"].mean(),
                "Best_Lambda_ROC": "",
                "Best_ROC_AUC": df_table1["Best_ROC_AUC"].mean(),
                "Paper_ROC_AUC": df_table1["Paper_ROC_AUC"].mean(),
                "AP_Reached_One": "",
                "ROC_Reached_One": "",
            }
        ]
    )
    df_table1_final = pd.concat([df_table1, avg_row_t1], ignore_index=True)

    avg_row_t2 = pd.DataFrame(
        [
            {
                "Subset": "Average",
                "Time_Best_AP_sec": df_table2["Time_Best_AP_sec"].mean(),
                "Time_Best_ROC_sec": df_table2["Time_Best_ROC_sec"].mean(),
                "Total_Search_Time_sec": df_table2["Total_Search_Time_sec"].mean(),
                "Paper_Time_sec": df_table2["Paper_Time_sec"].mean(),
                "Total_Evals": df_table2["Total_Evals"].mean(),
            }
        ]
    )
    df_table2_final = pd.concat([df_table2, avg_row_t2], ignore_index=True)

    is_all = len(dataset_names) == len(PAPER_RESULTS)
    suffix = "" if is_all else f"_{'_'.join(dataset_names)}"
    table1_csv_path = out_dir / f"Table1_Performance_Comparison{suffix}.csv"
    table2_csv_path = out_dir / f"Table2_RunningTime_Comparison{suffix}.csv"
    diag_csv_path = out_dir / f"Scale_Diagnostics{suffix}.csv"
    config_json_path = out_dir / f"Run_Config{suffix}.json"

    df_table1_final.to_csv(table1_csv_path, index=False, float_format="%.6f", na_rep="")
    df_table2_final.to_csv(table2_csv_path, index=False, float_format="%.6f", na_rep="")
    df_diag.to_csv(diag_csv_path, index=False, float_format="%.6f", na_rep="")

    config = {
        "method": "R3_Inflation_Gated_MAD + Hybrid_Memetic_Optimization3",
        "gate_mode": gate_mode,
        "tau": tau,
        "winsor_alpha": alpha,
        "global_algo": global_algo,
        "global_evals": global_evals,
        "polish_passes": polish_passes,
        "lambda_min": LAMBDA_MIN,
        "lambda_max": LAMBDA_MAX,
        "seed": seed,
        "early_stop": {
            "threshold": 1.0,
            "policy": "AP and ROC-AUC stop independently as soon as 1.0 is reached.",
        },
        "subsets": list(dataset_names),
        "output_directory": str(out_dir),
    }
    config_json_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 95)
    print(f"Results saved to:\n  - {table1_csv_path}\n  - {table2_csv_path}\n  - {diag_csv_path}")
    print("=" * 95)

    return {
        "table1": df_table1_final,
        "table2": df_table2_final,
        "diagnostics": df_diag,
        "config": config,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Run 3WNCROD with R3 adaptive radii + Hybrid Memetic optimization.",
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        default=["ALL"],
        type=str.upper,
        choices=sorted(set(PAPER_RESULTS) | set(DATASET_GROUPS) | {"ALL"}),
        metavar="DATASET",
        help="Main dataset codes (A, C, ...), subset names (A1, TH2), or ALL (default).",
    )
    parser.add_argument(
        "--global-algo",
        type=str.upper,
        choices=["DE", "CMAES"],
        default=DEFAULT_GLOBAL_ALGO,
        help=f"Phase 1 pymoo global algorithm (default: {DEFAULT_GLOBAL_ALGO}).",
    )
    parser.add_argument(
        "--global-evals",
        type=int,
        default=DEFAULT_GLOBAL_EVALS,
        help=f"Phase 1 max evaluations per metric (default: {DEFAULT_GLOBAL_EVALS}).",
    )
    parser.add_argument(
        "--polish-passes",
        type=int,
        default=DEFAULT_POLISH_PASSES,
        help=f"Phase 2 max coordinate polish passes (default: {DEFAULT_POLISH_PASSES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=DEFAULT_TAU,
        help=f"R3 inflation threshold tau (default: {DEFAULT_TAU}).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Winsor fallback alpha (default: {DEFAULT_ALPHA}).",
    )
    parser.add_argument(
        "--gate-mode",
        choices=("gated", "shrinkage"),
        default=DEFAULT_GATE_MODE,
        help=f"R3 gating policy (default: {DEFAULT_GATE_MODE}).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Default: result/14_RR_Opt.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the benchmark."""
    args = build_parser().parse_args(argv)
    selected = expand_dataset_arguments(args.datasets)
    run_rr_opt_pipeline(
        selected,
        global_algo=args.global_algo,
        global_evals=args.global_evals,
        polish_passes=args.polish_passes,
        seed=args.seed,
        tau=args.tau,
        alpha=args.alpha,
        gate_mode=args.gate_mode,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
