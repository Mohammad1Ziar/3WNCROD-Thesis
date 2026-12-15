"""
implementations/1_reproduction/run_reproduction.py
Reproduces the 3WNCROD paper experiments across all 30 benchmark subsets
(lambda in [0.1, 2.0] with step 0.1), using data_loaders and evaluators.

Outputs saved to result/1_reproduction/:
- Table1_Performance_Comparison.csv
- Table2_RunningTime_Comparison.csv
- lambda_roc_curves.csv
- Charts/Fig4_<label>_<dataset>.png (8 figures, 3 subset curves each)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Ensure project root is on sys.path so data_loaders and evaluators can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset, SUBSET_REGISTRY  # noqa: E402
from evaluators import evaluate_predictions  # noqa: E402

from wncrod import WNCROD  # noqa: E402
from paper_reference import PAPER_3WNCROD_RESULTS, FIG4_DATASETS  # noqa: E402


LAMBDAS: List[float] = [round(0.1 * i, 1) for i in range(1, 21)]
RESULT_DIR: Path = PROJECT_ROOT / "result" / "1_reproduction"
CHARTS_DIR: Path = RESULT_DIR / "Charts"


def plot_fig4_charts(
    roc_curves: Dict[str, List[float]],
    roc_lambdas: Dict[str, List[float]],
    charts_dir: Path,
) -> None:
    """Generates the 8 Fig. 4 sensitivity plots (ROC AUC vs lambda) for numerical/mixed datasets."""
    charts_dir.mkdir(parents=True, exist_ok=True)

    styles = [
        {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
        {"color": "#d62728", "marker": "s", "linestyle": "--"},
        {"color": "#2ca02c", "marker": "^", "linestyle": "-."},
    ]

    for subfig_label, dataset_name, subset_entries in FIG4_DATASETS:
        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)

        for idx, (registry_key, legend_label) in enumerate(subset_entries):
            style = styles[idx % len(styles)]
            ax.plot(
                roc_lambdas[registry_key],
                roc_curves[registry_key],
                label=legend_label,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.6,
                markersize=4.5,
            )

        first_lbl = subset_entries[0][1]
        last_lbl = subset_entries[-1][1]
        ax.set_title(f"({subfig_label}) {dataset_name} ({first_lbl}-{last_lbl})", fontsize=12)
        ax.set_xlabel(r"$\lambda$", fontsize=11)
        ax.set_ylabel("ROC AUC", fontsize=11)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlim(0.0, 2.05)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", frameon=True)

        fig.tight_layout()
        out_path = charts_dir / f"Fig4_{subfig_label}_{dataset_name}.png"
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved chart: {out_path}")


def run_all() -> None:
    """Runs the full 3WNCROD reproduction across all 30 subsets and exports tables & charts."""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    table1_rows: List[Dict[str, Any]] = []
    table2_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    roc_curves: Dict[str, List[float]] = {}
    roc_lambdas: Dict[str, List[float]] = {}

    subset_names = list(SUBSET_REGISTRY.keys())
    total_subsets = len(subset_names)

    for idx, subset_name in enumerate(subset_names, start=1):
        print(f"[{idx}/{total_subsets}] Processing subset {subset_name}...")
        X, y, X_tem = load_subset(subset_name)

        runs: List[Dict[str, Any]] = []
        roc_list: List[float] = []

        search_start = time.perf_counter()
        for lam in LAMBDAS:
            t0 = time.perf_counter()
            scores = WNCROD(X, X_tem, lam)
            elapsed = time.perf_counter() - t0

            metrics = evaluate_predictions(y, scores, X_tem=X_tem, elapsed_time=elapsed)
            roc_val = metrics["auroc"]
            ap_val = metrics["ap"]
            time_val = metrics["time_sec"]

            runs.append(
                {
                    "lambda": lam,
                    "roc": roc_val,
                    "ap": ap_val,
                    "time_sec": time_val,
                }
            )
            roc_list.append(roc_val)
            roc_lambdas.setdefault(subset_name, []).append(lam)
            curve_rows.append(
                {
                    "Subset": subset_name,
                    "Lambda": lam,
                    "ROC_AUC": roc_val,
                    "AP": ap_val,
                    "Time_Sec": time_val,
                }
            )

            if roc_val == 1.0 and ap_val == 1.0:
                break

        total_search_time = round(time.perf_counter() - search_start, 4)
        roc_curves[subset_name] = roc_list

        best_ap_run = max(runs, key=lambda r: r["ap"])
        best_roc_run = max(runs, key=lambda r: r["roc"])
        paper_ref = PAPER_3WNCROD_RESULTS[subset_name]

        table1_rows.append(
            {
                "Subset": subset_name,
                "Best_Lambda_AP": best_ap_run["lambda"],
                "Best_AP_Ours": best_ap_run["ap"],
                "Best_AP_Paper": paper_ref["ap"],
                "Best_Lambda_ROC": best_roc_run["lambda"],
                "Best_ROC_Ours": best_roc_run["roc"],
                "Best_ROC_Paper": paper_ref["roc"],
            }
        )

        table2_rows.append(
            {
                "Subset": subset_name,
                "Time_Best_AP_Sec": best_ap_run["time_sec"],
                "Time_Best_ROC_Sec": best_roc_run["time_sec"],
                "Total_Search_Time_Sec": total_search_time,
                "Paper_Time_Table8_Sec": paper_ref["time_sec"],
            }
        )

        print(
            f"    -> Best AP: {best_ap_run['ap']:.4f} (lambda={best_ap_run['lambda']}, paper={paper_ref['ap']:.3f}) | "
            f"Best ROC: {best_roc_run['roc']:.4f} (lambda={best_roc_run['lambda']}, paper={paper_ref['roc']:.3f}) | "
            f"Total Search Time: {total_search_time:.2f}s"
        )

    df_table1 = pd.DataFrame(table1_rows)
    df_table2 = pd.DataFrame(table2_rows)
    df_curves = pd.DataFrame(curve_rows)

    t1_path = RESULT_DIR / "Table1_Performance_Comparison.csv"
    t2_path = RESULT_DIR / "Table2_RunningTime_Comparison.csv"
    curves_path = RESULT_DIR / "lambda_roc_curves.csv"

    df_table1.to_csv(t1_path, index=False)
    df_table2.to_csv(t2_path, index=False)
    df_curves.to_csv(curves_path, index=False)

    print(f"\nSaved Table 1: {t1_path}")
    print(f"Saved Table 2: {t2_path}")
    print(f"Saved Lambda Curves: {curves_path}")

    plot_fig4_charts(roc_curves, roc_lambdas, CHARTS_DIR)
    print("\nReproduction completed successfully.")


if __name__ == "__main__":
    run_all()
