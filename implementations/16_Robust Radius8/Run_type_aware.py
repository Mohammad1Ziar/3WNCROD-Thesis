"""Benchmark runner for the type-aware/Gower 3WNCROD variant.

This file is intentionally a runner for manual use.  It is not executed as
part of implementation or validation work unless the user explicitly runs it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset
from data_loaders.criteria import SUBSET_REGISTRY
from evaluators import evaluate_predictions

from wncrod_type_aware import (
    WNCROD_type_aware,
    compute_type_aware_components,
)

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "result" / "16_Robust Radius8"
DEFAULT_LAMBDAS = [round(float(x), 1) for x in np.arange(0.1, 2.05, 0.1)]
NOMINAL_SUBSETS = {"L1", "L2", "L3", "M1", "M2", "M3"}
METRIC_KEYS = ("ap", "auroc")


def sweep_lambdas(lambdas, score_fn, metric_fn) -> dict[str, Any]:
    best: dict[str, dict[str, Any]] = {}
    complete = {key: False for key in METRIC_KEYS}
    stop_lambda: dict[str, float | None] = {key: None for key in METRIC_KEYS}
    stop_index: dict[str, int | None] = {key: None for key in METRIC_KEYS}
    records: list[dict[str, Any]] = []

    for index, lam in enumerate(lambdas):
        started = time.perf_counter()
        scores = score_fn(float(lam))
        elapsed = time.perf_counter() - started
        metrics = metric_fn(scores, elapsed)
        records.append({
            "lambda": float(lam),
            "ap": float(metrics["ap"]),
            "auroc": float(metrics["auroc"]),
            "time_sec": float(elapsed),
            "ap_search_active": not complete["ap"],
            "roc_search_active": not complete["auroc"],
        })
        for key in METRIC_KEYS:
            if complete[key]:
                continue
            value = float(metrics[key])
            if key not in best or value > float(best[key]["value"]):
                best[key] = {"value": value, "lambda": float(lam),
                             "time_sec": float(elapsed), "record_index": index}
            if value >= 1.0:
                complete[key] = True
                stop_lambda[key] = float(lam)
                stop_index[key] = index
        if all(complete.values()):
            break

    total = float(sum(row["time_sec"] for row in records))
    logical = {}
    for key in METRIC_KEYS:
        idx = stop_index[key]
        logical[key] = total if idx is None else float(
            sum(row["time_sec"] for row in records[: idx + 1])
        )
    return {
        "records": records, "best": best, "complete": complete,
        "stop_lambda": stop_lambda, "logical_search_time": logical,
        "shared_sweep_time": total, "evaluated_lambdas": len(records),
    }


def _validate_subsets(names: Iterable[str]) -> list[str]:
    result = [name.upper() for name in names]
    unknown = [name for name in result if name not in SUBSET_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown subset(s): {', '.join(unknown)}")
    return result


def _load_standard_baseline() -> dict[str, dict[str, float]]:
    """Load the canonical global-lambda baseline for side-by-side reporting."""
    path = PROJECT_ROOT / "result" / "2_Running Time Optimised" / "Table1_Performance_Comparison.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    result: dict[str, dict[str, float]] = {}
    for _, row in frame.iterrows():
        subset = str(row.get("Subset", ""))
        if not subset or subset == "Average":
            continue
        result[subset] = {
            "Std_AP": float(row["Best_AP"]),
            "Std_ROC_AUC": float(row["Best_ROC_AUC"]),
        }
    return result


def _generate_group_plots(
    subset_names: Sequence[str],
    sweep_data: Mapping[str, Mapping[str, Sequence[float]]],
    output_dir: Path,
) -> None:
    """Write family-level AP/ROC sweep charts when manually requested."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families: dict[str, list[str]] = {}
    for name in subset_names:
        families.setdefault(SUBSET_REGISTRY[name]["family"], []).append(name)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    markers = ["o", "s", "^"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for family, members in families.items():
        for metric, label, suffix in (("ap", "Average Precision (AP)", "AP"),
                                      ("auroc", "ROC-AUC", "ROC_AUC")):
            plt.figure(figsize=(8, 5))
            for i, name in enumerate(members):
                payload = sweep_data[name]
                plt.plot(payload["lambdas"], payload[metric],
                         marker=markers[i % len(markers)], color=colors[i % len(colors)],
                         linewidth=2.0, label=name)
            plt.title(f"{label} vs. lambda - {family}")
            plt.xlabel("lambda")
            plt.ylabel(label)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend(loc="best")
            plt.tight_layout()
            plt.savefig(output_dir / f"{family}_{suffix}_vs_lambda.png", dpi=300)
            plt.close()


def run_pipeline(
    subset_names: Sequence[str],
    output_dir: Path = DEFAULT_RESULTS_DIR,
    generate_charts: bool = True,
) -> dict[str, Any]:
    """Run the manual benchmark and write standard result artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    table1_rows: list[dict[str, Any]] = []
    table2_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    diagnostics_rows: list[dict[str, Any]] = []
    sweep_data: dict[str, dict[str, Sequence[float]]] = {}
    standard_baseline = _load_standard_baseline()

    for subset_name in subset_names:
        print(f"[{subset_name}] loading data and preparing type-aware distance...", flush=True)
        X, y, X_tem = load_subset(subset_name, validate=False)
        components = compute_type_aware_components(X)
        numeric_count = int(np.count_nonzero(components.numeric_mask))
        nominal_count = int(X.shape[1] - numeric_count)
        diagnostics_rows.append({
            "Subset": subset_name,
            "Numeric_Features": numeric_count,
            "Nominal_Features": nominal_count,
            "Numeric_Range_Min": float(np.min(components.ranges[components.numeric_mask]))
            if numeric_count else np.nan,
            "Numeric_Range_Median": float(np.median(components.ranges[components.numeric_mask]))
            if numeric_count else np.nan,
            "Numeric_Range_Max": float(np.max(components.ranges[components.numeric_mask]))
            if numeric_count else np.nan,
            "Distance_Mode": "gower",
        })
        lambdas = [1.0] if subset_name in NOMINAL_SUBSETS else DEFAULT_LAMBDAS

        def score_fn(lam: float) -> np.ndarray:
            return WNCROD_type_aware(
                X, X_tem, lam, precomputed_components=components
            )

        def metric_fn(scores: np.ndarray, elapsed: float) -> Mapping[str, float]:
            return evaluate_predictions(y, scores, X_tem, elapsed)

        result = sweep_lambdas(lambdas, score_fn, metric_fn)
        best_ap = result["best"]["ap"]
        best_auc = result["best"]["auroc"]
        for record in result["records"]:
            sweep_rows.append({"Subset": subset_name, **record})
        sweep_data[subset_name] = {
            "lambdas": [row["lambda"] for row in result["records"]],
            "ap": [row["ap"] for row in result["records"]],
            "auroc": [row["auroc"] for row in result["records"]],
        }
        baseline = standard_baseline.get(subset_name, {})
        table1_rows.append({
            "Subset": subset_name,
            "Best_Lambda_AP": best_ap["lambda"], "Best_AP": best_ap["value"],
            "Std_AP": baseline.get("Std_AP", np.nan),
            "Best_Lambda_ROC": best_auc["lambda"], "Best_ROC_AUC": best_auc["value"],
            "Std_ROC_AUC": baseline.get("Std_ROC_AUC", np.nan),
            "AP_Reached_One": result["complete"]["ap"],
            "ROC_Reached_One": result["complete"]["auroc"],
            "AP_Stop_Lambda": result["stop_lambda"]["ap"],
            "ROC_Stop_Lambda": result["stop_lambda"]["auroc"],
            "Evaluated_Lambdas": result["evaluated_lambdas"],
        })
        table2_rows.append({
            "Subset": subset_name,
            "Time_Best_AP_sec": best_ap["time_sec"],
            "Time_Best_ROC_sec": best_auc["time_sec"],
            "AP_Search_Time_sec": result["logical_search_time"]["ap"],
            "ROC_Search_Time_sec": result["logical_search_time"]["auroc"],
            "Shared_Sweep_Time_sec": result["shared_sweep_time"],
            "Evaluated_Lambdas": result["evaluated_lambdas"],
            "AP_Early_Stop": result["complete"]["ap"],
            "ROC_Early_Stop": result["complete"]["auroc"],
        })
        print(
            f"[{subset_name}] AP={best_ap['value']:.4f} at lambda={best_ap['lambda']:.1f}; "
            f"ROC={best_auc['value']:.4f} at lambda={best_auc['lambda']:.1f}; "
            f"evaluated={result['evaluated_lambdas']}",
            flush=True,
        )

    table1 = pd.DataFrame(table1_rows)
    table1 = pd.concat([table1, pd.DataFrame([{
        "Subset": "Average", "Best_Lambda_AP": np.nan,
        "Best_AP": table1["Best_AP"].mean(), "Std_AP": table1["Std_AP"].mean(),
        "Best_Lambda_ROC": np.nan,
        "Best_ROC_AUC": table1["Best_ROC_AUC"].mean(),
        "Std_ROC_AUC": table1["Std_ROC_AUC"].mean(),
    }])], ignore_index=True)
    table1.to_csv(output_dir / "Table1_Performance_Comparison.csv", index=False,
                  float_format="%.6f")
    pd.DataFrame(table2_rows).to_csv(
        output_dir / "Table2_RunningTime_Comparison.csv", index=False,
        float_format="%.6f")
    pd.DataFrame(sweep_rows).to_csv(
        output_dir / "Lambda_Sweep.csv", index=False, float_format="%.6f")
    pd.DataFrame(diagnostics_rows).to_csv(
        output_dir / "Distance_Diagnostics.csv", index=False, float_format="%.6f")
    config = {
        "distance_mode": "gower",
        "numeric_feature_rule": "all values <= 1.0",
        "numeric_dissimilarity": "abs(x-y) / observed column range",
        "nominal_dissimilarity": "0 if equal, otherwise 1",
        "characteristic_thresholds": {"d1": 1 / 3, "d2": 1 / 2, "d3": 0.9},
        "lambda_grid": DEFAULT_LAMBDAS,
        "nominal_subsets_single_lambda": {"value": 1.0,
                                           "subsets": sorted(NOMINAL_SUBSETS)},
        "early_stop": {"threshold": 1.0,
                        "policy": "AP and ROC-AUC stop independently"},
        "subsets": list(subset_names),
        "output_directory": str(output_dir),
        "charts_enabled": bool(generate_charts),
    }
    (output_dir / "Run_Config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if generate_charts:
        _generate_group_plots(subset_names, sweep_data, output_dir / "charts")
    return {"table1": table1, "table2": pd.DataFrame(table2_rows),
            "sweep": pd.DataFrame(sweep_rows),
            "diagnostics": pd.DataFrame(diagnostics_rows), "config": config}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run type-aware Gower 3WNCROD")
    parser.add_argument("--subsets", nargs="+", default=list(SUBSET_REGISTRY))
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--no-charts", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pipeline(_validate_subsets(args.subsets), Path(args.output_dir),
                 generate_charts=not args.no_charts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
