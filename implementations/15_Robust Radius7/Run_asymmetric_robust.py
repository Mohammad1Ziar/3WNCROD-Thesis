"""Benchmark runner for 3WNCROD with asymmetric / Huber robust radii.

Reuses the kernel in ``wncrod_asymmetric_robust.py``, the shared
``data_loaders`` package, and the shared ``evaluators`` package.

Early stop policy:
    AP and ROC-AUC stop independently once their value reaches 1.0; the shared
    lambda sweep ends when both metrics stop or the grid is exhausted.

Default output directory:
    ``result/15_Robust Radius7/<scale_mode>`` so both scale modes can be kept
    side by side.  Use ``--output-dir`` to override it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset
from data_loaders.criteria import SUBSET_REGISTRY
from evaluators import evaluate_predictions

CORE_PATH = Path(__file__).resolve().with_name("wncrod_asymmetric_robust.py")
SPEC = importlib.util.spec_from_file_location("wncrod_asymmetric_robust", CORE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load asymmetric-robust implementation from {CORE_PATH}")
CORE_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CORE_MODULE
SPEC.loader.exec_module(CORE_MODULE)
WNCROD_asymmetric_robust = CORE_MODULE.WNCROD_asymmetric_robust
compute_asymmetric_robust_scales = CORE_MODULE.compute_asymmetric_robust_scales

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "result" / "15_Robust Radius7"
DEFAULT_LAMBDAS = [round(float(x), 1) for x in np.arange(0.1, 2.05, 0.1)]
NOMINAL_SUBSETS = {"L1", "L2", "L3", "M1", "M2", "M3"}
METRIC_KEYS = ("ap", "auroc")
SCALE_MODES = ("upper_tail_winsorized_std", "huber_mscale")
DEFAULT_SCALE_MODE = "upper_tail_winsorized_std"

PAPER_RESULTS: Dict[str, Tuple[float, float, float]] = {
    "A1": (0.732, 0.437, 15.748),
    "A2": (0.692, 0.427, 19.689),
    "A3": (0.775, 0.278, 18.799),
    "C1": (0.990, 0.800, 0.219),
    "C2": (0.999, 0.993, 0.084),
    "C3": (0.997, 0.978, 0.467),
    "G1": (0.987, 0.561, 0.831),
    "G2": (0.986, 0.543, 0.398),
    "G3": (0.996, 0.501, 0.393),
    "H1": (0.989, 0.931, 0.009),
    "H2": (0.998, 0.973, 0.012),
    "H3": (0.988, 0.817, 0.011),
    "L1": (1.000, 1.000, 0.040),
    "L2": (1.000, 1.000, 0.011),
    "L3": (1.000, 1.000, 0.013),
    "MA1": (0.893, 0.355, 45.042),
    "MA2": (0.775, 0.073, 61.293),
    "MA3": (0.788, 0.187, 53.314),
    "M1": (0.985, 0.920, 18.533),
    "M2": (0.939, 0.898, 26.294),
    "M3": (0.978, 0.753, 17.812),
    "MU1": (1.000, 1.000, 110.730),
    "MU2": (1.000, 1.000, 93.271),
    "MU3": (1.000, 1.000, 101.388),
    "TH1": (0.985, 0.716, 3.940),
    "TH2": (0.985, 0.761, 6.714),
    "TH3": (0.992, 0.852, 6.941),
    "W1": (1.000, 1.000, 0.064),
    "W2": (1.000, 1.000, 0.131),
    "W3": (0.995, 0.921, 0.061),
}


def sweep_lambdas(
    lambdas: Sequence[float],
    score_fn: Callable[[float], np.ndarray],
    metric_fn: Callable[[np.ndarray, float], Mapping[str, float]],
) -> Dict[str, Any]:
    """Evaluate a shared lambda sweep with independent metric early stops."""
    best: Dict[str, Dict[str, Any]] = {}
    complete: Dict[str, bool] = {key: False for key in METRIC_KEYS}
    stop_lambda: Dict[str, float | None] = {key: None for key in METRIC_KEYS}
    stop_index: Dict[str, int | None] = {key: None for key in METRIC_KEYS}
    records: List[Dict[str, Any]] = []

    for index, lam in enumerate(lambdas):
        started = time.perf_counter()
        scores = score_fn(float(lam))
        elapsed = time.perf_counter() - started
        metrics = metric_fn(scores, elapsed)

        record: Dict[str, Any] = {
            "lambda": float(lam),
            "ap": float(metrics["ap"]),
            "auroc": float(metrics["auroc"]),
            "time_sec": float(elapsed),
            "ap_search_active": not complete["ap"],
            "roc_search_active": not complete["auroc"],
        }
        records.append(record)

        for key in METRIC_KEYS:
            if complete[key]:
                continue
            value = float(metrics[key])
            if key not in best or value > float(best[key]["value"]):
                best[key] = {
                    "value": value,
                    "lambda": float(lam),
                    "time_sec": float(elapsed),
                    "record_index": index,
                }
            if value >= 1.0:
                complete[key] = True
                stop_lambda[key] = float(lam)
                stop_index[key] = index

        if all(complete.values()):
            break

    if not records:
        raise ValueError("The lambda grid must contain at least one value")

    total_time = float(sum(record["time_sec"] for record in records))
    logical_search_time: Dict[str, float] = {}
    for key in METRIC_KEYS:
        index = stop_index[key]
        if index is None:
            logical_search_time[key] = total_time
        else:
            logical_search_time[key] = float(
                sum(record["time_sec"] for record in records[: index + 1])
            )

    return {
        "records": records,
        "best": best,
        "complete": complete,
        "stop_lambda": stop_lambda,
        "stop_reason": {
            key: ("reached_one" if complete[key] else "grid_exhausted")
            for key in METRIC_KEYS
        },
        "logical_search_time": logical_search_time,
        "shared_sweep_time": total_time,
        "evaluated_lambdas": len(records),
    }


def _load_standard_baseline() -> Dict[str, Dict[str, float]]:
    """Load the existing standard-scale comparison table when available."""
    baseline_path = (
        PROJECT_ROOT
        / "result"
        / "2_Running Time Optimised"
        / "Table1_Performance_Comparison.csv"
    )
    if not baseline_path.exists():
        return {}

    frame = pd.read_csv(baseline_path)
    baseline: Dict[str, Dict[str, float]] = {}
    for _, row in frame.iterrows():
        if str(row.get("Subset", "")) == "Average":
            continue
        baseline[str(row["Subset"])] = {
            "Std_AP": float(row["Best_AP"]),
            "Std_ROC_AUC": float(row["Best_ROC_AUC"]),
        }
    return baseline


def _resolve_output_dir(
    raw_output_dir: str | Path | None,
    scale_mode: str,
) -> Path:
    """Resolve an output path without creating it."""
    if raw_output_dir is None:
        return DEFAULT_RESULTS_DIR / scale_mode
    path = Path(raw_output_dir).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _validate_subsets(subset_names: Iterable[str]) -> List[str]:
    """Normalize and validate requested benchmark subset names."""
    normalized = [name.upper() for name in subset_names]
    unknown = [name for name in normalized if name not in SUBSET_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown subset(s): {', '.join(unknown)}. "
            f"Available: {', '.join(SUBSET_REGISTRY)}"
        )
    return normalized


def _scale_diagnostics(scale_result: Any) -> Dict[str, Any]:
    """Summarize asymmetric / Huber scale diagnostics for one subset."""
    numeric_mask = np.asarray(scale_result.numeric_mask, dtype=bool)
    sources = tuple(scale_result.sources)
    source_counts = Counter(sources)

    upper = np.asarray(scale_result.upper_cutoffs, dtype=np.float64)[numeric_mask]
    upper = upper[np.isfinite(upper)]
    iterations = np.asarray(scale_result.huber_iterations, dtype=np.int64)[numeric_mask]
    positive_iterations = iterations[iterations > 0]

    return {
        "Numeric_Features": len(sources),
        "Upper_Tail_Sources": int(
            source_counts.get("upper_tail_winsorized_std", 0)
        ),
        "Upper_Tail_Fallback_Sources": int(
            source_counts.get("upper_tail_winsorized_std_fallback_std", 0)
        ),
        "Huber_Sources": int(source_counts.get("huber_mscale", 0)),
        "Zero_Sources": int(source_counts.get("zero", 0)),
        "Upper_Cutoff_Min": float(np.min(upper)) if upper.size else np.nan,
        "Upper_Cutoff_Median": float(np.median(upper)) if upper.size else np.nan,
        "Upper_Cutoff_Max": float(np.max(upper)) if upper.size else np.nan,
        "Huber_Iterations_Mean": (
            float(np.mean(positive_iterations))
            if positive_iterations.size
            else np.nan
        ),
        "Huber_Iterations_Max": int(np.max(iterations)) if iterations.size else 0,
    }


def _generate_group_plots(
    subset_names: Sequence[str],
    sweep_data: Mapping[str, Mapping[str, Sequence[float]]],
    output_dir: Path,
) -> None:
    """Create family-level AP/ROC plots, allowing different sweep lengths."""
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    families: Dict[str, List[str]] = {}
    for name in subset_names:
        family = SUBSET_REGISTRY[name]["family"]
        families.setdefault(family, []).append(name)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    markers = ["o", "s", "^"]

    for family, members in families.items():
        for metric, metric_label, suffix in (
            ("ap", "Average Precision (AP)", "AP"),
            ("auroc", "ROC-AUC", "ROC_AUC"),
        ):
            plt.figure(figsize=(8, 5))
            for index, name in enumerate(members):
                payload = sweep_data[name]
                plt.plot(
                    payload["lambdas"],
                    payload[metric],
                    marker=markers[index % len(markers)],
                    linewidth=2.0,
                    markersize=5,
                    color=colors[index % len(colors)],
                    label=name,
                )
            plt.title(
                f"{metric_label} vs. lambda - {family}",
                fontsize=13,
                fontweight="bold",
            )
            plt.xlabel("lambda (radius adjustment parameter)", fontsize=11)
            plt.ylabel(metric_label, fontsize=11)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend(loc="best", fontsize=10)
            plt.tight_layout()
            plt.savefig(output_dir / f"{family}_{suffix}_vs_lambda.png", dpi=300)
            plt.close()


def run_pipeline(
    subset_names: Sequence[str],
    scale_mode: str,
    alpha: float,
    huber_c: float,
    huber_tol: float,
    huber_max_iter: int,
    output_dir: Path,
    generate_charts: bool = True,
) -> Dict[str, Any]:
    """Run the asymmetric / Huber robust-radius benchmark and write artifacts."""
    if scale_mode not in SCALE_MODES:
        raise ValueError(
            f"scale_mode must be one of {SCALE_MODES}; got {scale_mode!r}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    standard_baseline = _load_standard_baseline()

    table1_rows: List[Dict[str, Any]] = []
    table2_rows: List[Dict[str, Any]] = []
    sweep_rows: List[Dict[str, Any]] = []
    diagnostics_rows: List[Dict[str, Any]] = []
    sweep_data: Dict[str, Dict[str, Sequence[float]]] = {}

    print("=" * 90)
    print("3WNCROD - Asymmetric / Huber Robust Radius (Robust Radius 7)")
    print(f"Output directory: {output_dir}")
    print(
        f"scale_mode: {scale_mode} | alpha: {alpha} | "
        f"huber_c: {huber_c} | huber_tol: {huber_tol} | "
        f"huber_max_iter: {huber_max_iter}"
    )
    print("Early stop: AP and ROC-AUC stop independently when they reach 1.0")
    print("=" * 90)

    for subset_name in subset_names:
        paper_auc, paper_ap, paper_time = PAPER_RESULTS[subset_name]

        X, y, X_tem = load_subset(subset_name, validate=False)
        lambdas = [1.0] if subset_name in NOMINAL_SUBSETS else DEFAULT_LAMBDAS

        scale_result = compute_asymmetric_robust_scales(
            X,
            scale_mode=scale_mode,
            alpha=alpha,
            huber_c=huber_c,
            huber_tol=huber_tol,
            huber_max_iter=huber_max_iter,
        )
        scales = np.asarray(scale_result.scales, dtype=np.float64)
        diagnostics_rows.append(
            {"Subset": subset_name, **_scale_diagnostics(scale_result)}
        )

        def score_fn(
            lam: float,
            _X: np.ndarray = X,
            _X_tem: np.ndarray = X_tem,
            _scales: np.ndarray = scales,
        ) -> np.ndarray:
            return WNCROD_asymmetric_robust(
                _X,
                _X_tem,
                lammda=lam,
                scale_mode=scale_mode,
                alpha=alpha,
                huber_c=huber_c,
                huber_tol=huber_tol,
                huber_max_iter=huber_max_iter,
                precomputed_scales=_scales,
            )

        def metric_fn(
            scores: np.ndarray,
            elapsed: float,
            _y: np.ndarray = y,
            _X_tem: np.ndarray = X_tem,
        ) -> Mapping[str, float]:
            return evaluate_predictions(
                y_true=_y,
                scores=scores,
                X_tem=_X_tem,
                elapsed_time=elapsed,
            )

        result = sweep_lambdas(lambdas, score_fn, metric_fn)
        best_ap = result["best"]["ap"]
        best_auc = result["best"]["auroc"]

        for record in result["records"]:
            sweep_rows.append({"Subset": subset_name, **record})

        sweep_data[subset_name] = {
            "lambdas": [record["lambda"] for record in result["records"]],
            "ap": [record["ap"] for record in result["records"]],
            "auroc": [record["auroc"] for record in result["records"]],
        }

        baseline = standard_baseline.get(subset_name, {})
        table1_rows.append(
            {
                "Subset": subset_name,
                "Best_Lambda_AP": best_ap["lambda"],
                "Best_AP": best_ap["value"],
                "Paper_AP": paper_ap,
                "Std_AP": baseline.get("Std_AP", np.nan),
                "Best_Lambda_ROC": best_auc["lambda"],
                "Best_ROC_AUC": best_auc["value"],
                "Paper_ROC_AUC": paper_auc,
                "Std_ROC_AUC": baseline.get("Std_ROC_AUC", np.nan),
                "AP_Reached_One": result["complete"]["ap"],
                "ROC_Reached_One": result["complete"]["auroc"],
                "AP_Stop_Lambda": result["stop_lambda"]["ap"],
                "ROC_Stop_Lambda": result["stop_lambda"]["auroc"],
                "Evaluated_Lambdas": result["evaluated_lambdas"],
            }
        )
        table2_rows.append(
            {
                "Subset": subset_name,
                "Time_Best_AP_sec": best_ap["time_sec"],
                "Time_Best_ROC_sec": best_auc["time_sec"],
                "AP_Search_Time_sec": result["logical_search_time"]["ap"],
                "ROC_Search_Time_sec": result["logical_search_time"]["auroc"],
                "Shared_Sweep_Time_sec": result["shared_sweep_time"],
                "Paper_Time_sec": paper_time,
                "Evaluated_Lambdas": result["evaluated_lambdas"],
                "AP_Early_Stop": result["complete"]["ap"],
                "ROC_Early_Stop": result["complete"]["auroc"],
            }
        )

        print(
            f"[{subset_name:4s}] lambdas={result['evaluated_lambdas']:2d} | "
            f"AP={best_ap['value']:.4f} (lambda={best_ap['lambda']:.1f}, "
            f"stop={result['complete']['ap']}) | "
            f"ROC={best_auc['value']:.4f} (lambda={best_auc['lambda']:.1f}, "
            f"stop={result['complete']['auroc']}) | "
            f"sweep={result['shared_sweep_time']:.3f}s"
        )

    table1 = pd.DataFrame(table1_rows)
    table2 = pd.DataFrame(table2_rows)
    sweep_frame = pd.DataFrame(sweep_rows)
    diagnostics_frame = pd.DataFrame(diagnostics_rows)

    avg_t1 = pd.DataFrame(
        [
            {
                "Subset": "Average",
                "Best_Lambda_AP": np.nan,
                "Best_AP": table1["Best_AP"].mean(),
                "Paper_AP": table1["Paper_AP"].mean(),
                "Std_AP": table1["Std_AP"].mean(),
                "Best_Lambda_ROC": np.nan,
                "Best_ROC_AUC": table1["Best_ROC_AUC"].mean(),
                "Paper_ROC_AUC": table1["Paper_ROC_AUC"].mean(),
                "Std_ROC_AUC": table1["Std_ROC_AUC"].mean(),
                "AP_Reached_One": "",
                "ROC_Reached_One": "",
                "AP_Stop_Lambda": np.nan,
                "ROC_Stop_Lambda": np.nan,
                "Evaluated_Lambdas": table1["Evaluated_Lambdas"].mean(),
            }
        ]
    )
    table1_out = pd.concat([table1, avg_t1], ignore_index=True)

    table1_out.to_csv(
        output_dir / "Table1_Performance_Comparison.csv",
        index=False,
        float_format="%.6f",
    )
    table2.to_csv(
        output_dir / "Table2_RunningTime_Comparison.csv",
        index=False,
        float_format="%.6f",
    )
    sweep_frame.to_csv(
        output_dir / "Lambda_Sweep.csv", index=False, float_format="%.6f"
    )
    diagnostics_frame.to_csv(
        output_dir / "Scale_Diagnostics.csv", index=False, float_format="%.6f"
    )

    config = {
        "scale_mode": scale_mode,
        "alpha": alpha,
        "huber_c": huber_c,
        "huber_tol": huber_tol,
        "huber_max_iter": huber_max_iter,
        "huber_rho_consistency": (
            "beta = E[rho_c(Z)] for Z ~ N(0, 1); "
            "rho_c(u) = u^2/2 for |u| <= c, otherwise c|u| - c^2/2"
        ),
        "lambda_grid": DEFAULT_LAMBDAS,
        "nominal_subsets_single_lambda": {
            "value": 1.0,
            "subsets": sorted(NOMINAL_SUBSETS),
        },
        "early_stop": {
            "threshold": 1.0,
            "policy": (
                "AP and ROC-AUC stop independently; each lambda is scored once "
                "and the shared sweep ends when both metrics stop or the grid ends"
            ),
        },
        "subsets": list(subset_names),
        "output_directory": str(output_dir),
        "charts_enabled": generate_charts,
    }
    (output_dir / "Run_Config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if generate_charts:
        _generate_group_plots(subset_names, sweep_data, output_dir / "charts")

    print("\nPerformance table:")
    print(table1_out.to_string(index=False))
    print(f"\nArtifacts saved to: {output_dir}")

    return {
        "table1": table1_out,
        "table2": table2,
        "sweep": sweep_frame,
        "diagnostics": diagnostics_frame,
        "config": config,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run 3WNCROD with asymmetric Upper-Tail Winsorized or Huber M-scale "
            "robust radii."
        ),
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=list(PAPER_RESULTS.keys()),
        help="Subset names to run; default: all 30 benchmark subsets.",
    )
    parser.add_argument(
        "--scale-mode",
        choices=SCALE_MODES,
        default=DEFAULT_SCALE_MODE,
        help=(
            "Robust scale mode; default: upper_tail_winsorized_std."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Upper-tail Winsor fraction for upper_tail_winsorized_std; default: 0.05.",
    )
    parser.add_argument(
        "--huber-c",
        type=float,
        default=1.345,
        help="Huber tuning constant c for huber_mscale; default: 1.345.",
    )
    parser.add_argument(
        "--huber-tol",
        type=float,
        default=1e-9,
        help="Convergence tolerance for the Huber solver; default: 1e-9.",
    )
    parser.add_argument(
        "--huber-max-iter",
        type=int,
        default=100,
        help="Maximum Huber outer iterations; default: 100.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory. Default: "
            "result/15_Robust Radius7/<scale_mode>."
        ),
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip family-level PNG charts while retaining all CSV/JSON outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the benchmark."""
    args = build_parser().parse_args(argv)
    subset_names = _validate_subsets(args.subsets)
    output_dir = _resolve_output_dir(args.output_dir, args.scale_mode)
    run_pipeline(
        subset_names=subset_names,
        scale_mode=args.scale_mode,
        alpha=args.alpha,
        huber_c=args.huber_c,
        huber_tol=args.huber_tol,
        huber_max_iter=args.huber_max_iter,
        output_dir=output_dir,
        generate_charts=not args.no_charts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

