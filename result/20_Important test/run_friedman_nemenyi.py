"""
Friedman and Nemenyi analysis for 3WNCROD + the FeatureWise idea.

The script:
1) extracts Tables 6 (ROC AUC) and 7 (AP) from the baseline paper Markdown;
2) loads the FeatureWise results from result/3_FeatureWise;
3) reproduces the paper's 14-algorithm Friedman statistic and Nemenyi CD;
4) repeats both tests for 15 algorithms (the 14 paper algorithms plus
   3WNCROD-FW);
5) writes audit tables, figures, JSON metadata, and a Persian Markdown report.

Run from any directory:
    py -3.13 "result/20_Important test/run_friedman_nemenyi.py"
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, rankdata, studentized_range

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
PAPER_MD = PROJECT_ROOT / "baseline" / "papers" / "0.13. 3wncrod.md"
FEATUREWISE_CSV = (
    PROJECT_ROOT
    / "result"
    / "3_FeatureWise"
    / "Table1_Performance_Comparison_A1_A2_A3_C1_C2_C3_G1_G2_G3_H1_H2_H3_"
    "L1_L2_L3_MA1_MA2_MA3_M1_M2_M3_MU1_MU2_MU3_TH1_TH2_TH3_W1_W2_W3.csv"
)

DATASETS = [
    "A1", "A2", "A3", "C1", "C2", "C3", "G1", "G2", "G3",
    "H1", "H2", "H3", "L1", "L2", "L3", "MA1", "MA2", "MA3",
    "M1", "M2", "M3", "MU1", "MU2", "MU3", "TH1", "TH2", "TH3",
    "W1", "W2", "W3",
]

PAPER_METHODS = [
    "DIS", "RMF", "GrC", "ITB", "BD", "ODGrCR", "VOS", "POD",
    "WNINOD", "MIX", "WFRDA", "AE", "VAE", "3WNCROD",
]
NEW_METHOD = "3WNCROD-FW"
ALL_METHODS = PAPER_METHODS + [NEW_METHOD]
ALPHA = 0.05

# Reference values printed in Section 6.3 of the baseline paper.
PAPER_REPORTED_FRIEDMAN = 10.0433
PAPER_REPORTED_CD = 3.6227


def extract_paper_table(text: str, start_marker: str, end_marker: str) -> pd.DataFrame:
    """Extract a 30 x 14 paper table from the extracted Markdown text."""
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    section = text[start:end]

    dataset_pattern = "|".join(re.escape(d) for d in DATASETS)
    row_pattern = re.compile(
        rf"(?<![A-Za-z0-9])({dataset_pattern})\s+"
        rf"((?:\d+\.\d+\s+){{13}}\d+\.\d+)"
    )
    values: dict[str, list[float]] = {}
    for match in row_pattern.finditer(section):
        values[match.group(1)] = [float(v) for v in match.group(2).split()]

    missing = [d for d in DATASETS if d not in values]
    if missing:
        raise ValueError(f"Could not extract these paper rows: {missing}")
    extra = [d for d in values if d not in DATASETS]
    if extra:
        raise ValueError(f"Unexpected extracted rows: {extra}")

    frame = pd.DataFrame.from_dict(values, orient="index", columns=PAPER_METHODS)
    frame.index.name = "Dataset"
    return frame.loc[DATASETS]


def load_featurewise() -> tuple[pd.Series, pd.Series]:
    """Load the ROC-AUC and AP values for the implemented idea."""
    frame = pd.read_csv(FEATUREWISE_CSV)
    if "Subset" not in frame.columns:
        raise ValueError("FeatureWise CSV does not contain a Subset column")
    frame = frame.set_index("Subset")
    missing = [d for d in DATASETS if d not in frame.index]
    if missing:
        raise ValueError(f"FeatureWise CSV is missing subsets: {missing}")

    roc = pd.to_numeric(frame.loc[DATASETS, "Best_ROC_AUC"], errors="raise")
    ap = pd.to_numeric(frame.loc[DATASETS, "Best_AP"], errors="raise")
    if not np.isfinite(roc).all() or not np.isfinite(ap).all():
        raise ValueError("FeatureWise results contain missing or non-finite values")
    return roc, ap


def average_ranks(scores: pd.DataFrame) -> pd.DataFrame:
    """Rank algorithms within every dataset; highest score receives rank 1.

    Ties receive the arithmetic mean of the ranks they span, exactly as in
    the baseline paper.
    """
    ranks = np.vstack(
        [rankdata(row.to_numpy(dtype=float), method="average") for _, row in scores.iterrows()]
    )
    return pd.DataFrame(ranks, index=scores.index, columns=scores.columns)


def friedman_with_tie_correction(ranks: pd.DataFrame) -> dict[str, float]:
    """Tie-corrected Friedman test implemented directly from the formula."""
    n, k = ranks.shape
    rank_values = ranks.to_numpy(dtype=float)
    mean_ranks = rank_values.mean(axis=0)
    q_raw = (
        12.0 / (n * k * (k + 1.0)) * np.sum(mean_ranks**2)
        - 3.0 * n * (k + 1.0)
    )

    tie_term = 0.0
    for row in rank_values:
        _, counts = np.unique(row, return_counts=True)
        tied_counts = counts[counts > 1]
        tie_term += np.sum(tied_counts**3 - tied_counts)
    tie_correction = 1.0 - tie_term / (k * (k**2 - 1.0))
    statistic = q_raw / tie_correction

    df1 = k - 1
    df2 = (k - 1) * (n - 1)
    p_value = float(scipy.stats.f.sf(statistic, df1, df2))
    critical_f = float(scipy.stats.f.ppf(1.0 - ALPHA, df1, df2))
    return {
        "statistic": float(statistic),
        "df1": int(df1),
        "df2": int(df2),
        "p_value": p_value,
        "critical_f": critical_f,
        "tie_correction": float(tie_correction),
        "q_raw": float(q_raw),
    }


def nemenyi_cd(method_count: int, dataset_count: int, alpha: float = ALPHA) -> dict[str, float]:
    """Nemenyi critical difference (Demsar formulation).

    CD = q_alpha * sqrt(M(M + 1) / (6N)), where q_alpha is the critical value
    of the studentized range distribution with M groups and infinite df.
    """
    q_alpha = float(studentized_range.ppf(1.0 - alpha, method_count, np.inf))
    cd = q_alpha * math.sqrt(method_count * (method_count + 1) / (6.0 * dataset_count))
    return {"q_alpha": q_alpha, "critical_difference": cd}


def pairwise_nemenyi(
    average_ranks: pd.Series, cd: float, metric: str
) -> pd.DataFrame:
    """Mark every method pair separated by more than the Nemenyi CD."""
    rows: list[dict[str, object]] = []
    ordered = average_ranks.sort_values()
    names = list(ordered.index)
    for i, method_a in enumerate(names):
        for method_b in names[i + 1 :]:
            rank_a = float(ordered[method_a])
            rank_b = float(ordered[method_b])
            difference = abs(rank_a - rank_b)
            rows.append(
                {
                    "Metric": metric,
                    "Method_A": method_a,
                    "Average_Rank_A": rank_a,
                    "Method_B": method_b,
                    "Average_Rank_B": rank_b,
                    "Absolute_Rank_Difference": difference,
                    "CD_0.05": cd,
                    "Significant": difference > cd,
                    "Significant_At_0.05": "Yes" if difference > cd else "No",
                }
            )
    return pd.DataFrame(rows)


def draw_cd_diagram(
    average_ranks: pd.Series,
    cd: float,
    metric: str,
    output_stem: Path,
    highlight: str = NEW_METHOD,
) -> None:
    """Draw a publication-style critical-difference diagram."""
    ordered = average_ranks.sort_values()
    labels = list(ordered.index)
    values = ordered.to_numpy(dtype=float)
    positions = np.arange(1, len(labels) + 1, dtype=float)

    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.hlines(1.0, 1.0, len(labels), color="#2f2f2f", linewidth=1.5, zorder=1)
    for pos, value, label in zip(positions, values, labels):
        is_new = label == highlight
        ax.vlines(pos, 0.92, 1.0, color="#2f2f2f", linewidth=1.1, zorder=1)
        ax.scatter(
            pos,
            1.0,
            s=90 if is_new else 55,
            color="#d1495b" if is_new else "#2f6f9f",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        offset = 0.16 if pos % 2 else -0.22
        va = "bottom" if offset > 0 else "top"
        ax.text(
            pos,
            1.0 + offset,
            f"{label}\n({value:.3f})",
            ha="center",
            va=va,
            fontsize=9.5 if is_new else 8.6,
            fontweight="bold" if is_new else "normal",
            color="#9b1c31" if is_new else "#202020",
            zorder=4,
        )

    best_x = positions[0]
    ax.plot([best_x, best_x + cd], [1.08, 1.08], color="#444444", linewidth=2.0)
    ax.plot([best_x, best_x], [1.04, 1.12], color="#444444", linewidth=1.3)
    ax.plot([best_x + cd, best_x + cd], [1.04, 1.12], color="#444444", linewidth=1.3)
    ax.text(
        best_x + cd / 2.0,
        1.125,
        f"CD = {cd:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

    ax.set_xlim(0.45, len(labels) + 0.55)
    ax.set_ylim(0.60, 1.42)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlabel("Average rank (lower is better)", fontsize=11)
    ax.set_title(
        f"Nemenyi critical-difference diagram — {metric}\n"
        f"15 methods, 30 data subsets, alpha = {ALPHA:.2f}",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def p_text(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"= {value:.6f}"


def method_group(featurewise_rank: float, cd: float, average_ranks: pd.Series) -> str:
    """Label the Nemenyi grouping based on rank intervals around the new method."""
    lower = featurewise_rank - cd
    upper = featurewise_rank + cd
    grouped = average_ranks[(average_ranks >= lower) & (average_ranks <= upper)].index.tolist()
    return ", ".join(grouped)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paper_text = PAPER_MD.read_text(encoding="utf-8")

    roc_paper = extract_paper_table(paper_text, "TABLE 6:", "TABLE 7:")
    ap_paper = extract_paper_table(paper_text, "TABLE 7:", "TABLE 8:")
    fw_roc, fw_ap = load_featurewise()

    roc_15 = roc_paper.copy()
    roc_15[NEW_METHOD] = fw_roc
    ap_15 = ap_paper.copy()
    ap_15[NEW_METHOD] = fw_ap

    # Control analysis: reproduce the baseline paper's reported numbers.
    roc_14_ranks = average_ranks(roc_paper)
    baseline_control = friedman_with_tie_correction(roc_14_ranks)
    baseline_control_cd = nemenyi_cd(len(PAPER_METHODS), len(DATASETS))
    scipy_control = friedmanchisquare(*roc_14_ranks.to_numpy().T)
    reproduction = {
        "paper_reported_friedman_statistic": PAPER_REPORTED_FRIEDMAN,
        "recomputed_friedman_statistic": baseline_control["statistic"],
        "friedman_absolute_difference": abs(
            baseline_control["statistic"] - PAPER_REPORTED_FRIEDMAN
        ),
        "friedman_reproduced_within_0_001": bool(
            abs(baseline_control["statistic"] - PAPER_REPORTED_FRIEDMAN) < 0.001
        ),
        "scipy_friedman_statistic": float(scipy_control.statistic),
        "scipy_friedman_p_value": float(scipy_control.pvalue),
        "paper_reported_cd_0_05": PAPER_REPORTED_CD,
        "recomputed_cd_0_05": baseline_control_cd["critical_difference"],
        "cd_absolute_difference": abs(
            baseline_control_cd["critical_difference"] - PAPER_REPORTED_CD
        ),
        "cd_reproduced_within_0_001": bool(
            abs(
                baseline_control_cd["critical_difference"] - PAPER_REPORTED_CD
            )
            < 0.001
        ),
        "q_alpha_0_05": baseline_control_cd["q_alpha"],
        "tie_correction": baseline_control["tie_correction"],
        "methods": PAPER_METHODS,
        "datasets": DATASETS,
    }

    summary_rows: list[dict[str, object]] = []
    analysis_data: dict[str, dict[str, object]] = {}

    for metric, matrix in (("ROC_AUC", roc_15), ("AP", ap_15)):
        ranks = average_ranks(matrix)
        friedman = friedman_with_tie_correction(ranks)
        nemenyi = nemenyi_cd(len(ALL_METHODS), len(DATASETS))
        average = ranks.mean(axis=0).sort_values()
        pairwise = pairwise_nemenyi(average, nemenyi["critical_difference"], metric)

        matrix.to_csv(OUTPUT_DIR / f"Combined_Performance_Matrix_{metric}.csv", float_format="%.6f")
        ranks.to_csv(OUTPUT_DIR / f"Per_Dataset_Ranks_{metric}.csv", float_format="%.6f")
        average.rename("Average_Rank").to_csv(
            OUTPUT_DIR / f"Average_Ranks_{metric}.csv", float_format="%.6f"
        )
        pairwise.to_csv(
            OUTPUT_DIR / f"Pairwise_Nemenyi_{metric}.csv", index=False, float_format="%.6f"
        )
        draw_cd_diagram(
            average,
            nemenyi["critical_difference"],
            metric.replace("_", "-"),
            OUTPUT_DIR / f"CD_Diagram_{metric}",
        )

        new_rank = float(average[NEW_METHOD])
        new_row = average.rank(method="min").loc[NEW_METHOD]
        significant_against = pairwise.loc[
            (pairwise["Method_A"] == NEW_METHOD) | (pairwise["Method_B"] == NEW_METHOD)
        ].copy()
        significant_against = significant_against[significant_against["Significant"]]
        significant_against_names = []
        for _, row in significant_against.iterrows():
            other = row["Method_B"] if row["Method_A"] == NEW_METHOD else row["Method_A"]
            significant_against_names.append(other)

        summary_rows.append(
            {
                "Metric": metric,
                "Analysis_Set": "15 methods (paper 14 + 3WNCROD-FW)",
                "M_Methods": len(ALL_METHODS),
                "N_Datasets": len(DATASETS),
                "Friedman_Statistic": friedman["statistic"],
                "df1": friedman["df1"],
                "df2": friedman["df2"],
                "Friedman_p_value": friedman["p_value"],
                "Alpha": ALPHA,
                "Critical_F": friedman["critical_f"],
                "Reject_H0": "Yes" if friedman["p_value"] < ALPHA else "No",
                "Tie_Correction": friedman["tie_correction"],
                "Tukey_q_Alpha": nemenyi["q_alpha"],
                "Nemenyi_CD": nemenyi["critical_difference"],
                "FeatureWise_Average_Rank": new_rank,
                "FeatureWise_Rank_Among_15": int(new_row),
                "FeatureWise_Significant_Against": "; ".join(significant_against_names),
                "FeatureWise_Nemenyi_Group": method_group(
                    new_rank, nemenyi["critical_difference"], average
                ),
            }
        )
        analysis_data[metric] = {
            "matrix": matrix,
            "ranks": ranks,
            "average": average,
            "friedman": friedman,
            "nemenyi": nemenyi,
            "pairwise": pairwise,
            "significant_against": significant_against_names,
            "new_rank": new_rank,
            "new_rank_position": int(new_row),
        }

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "Friedman_Nemenyi_Summary.csv", index=False, float_format="%.10f"
    )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "alpha": ALPHA,
        "ranking": "Within-dataset ascending rank; higher performance = rank 1; ties averaged",
        "friedman": "Tie-corrected Friedman test over per-dataset ranks",
        "nemenyi": "CD = q_alpha * sqrt(M(M+1)/(6N)); studentized range q with infinite df",
        "baseline_reproduction_control": reproduction,
        "source_files": {
            "paper_markdown": str(PAPER_MD),
            "featurewise_results": str(FEATUREWISE_CSV),
        },
    }
    (OUTPUT_DIR / "Analysis_Manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Build a concise Persian report from the computed results.
    roc = analysis_data["ROC_AUC"]
    ap = analysis_data["AP"]
    roc_average = roc["average"]
    ap_average = ap["average"]
    roc_new = float(roc_average[NEW_METHOD])
    ap_new = float(ap_average[NEW_METHOD])
    roc_position = int(roc_average.rank(method="min")[NEW_METHOD])
    ap_position = int(ap_average.rank(method="min")[NEW_METHOD])

    report = f"""# Friedman و Nemenyi برای ایدهٔ FeatureWise در 3WNCROD

## خلاصهٔ اجرایی

- داده‌های مقاله از جدول‌های ۶ (ROC AUC) و ۷ (AP) مقالهٔ بیس‌لاین استخراج شد.
- نتایج ایدهٔ `3WNCROD-FW` از `result/3_FeatureWise/Table1_Performance_Comparison_...csv` خوانده شد.
- مجموعهٔ اصلی شامل **M = {len(ALL_METHODS)} روش** و **N = {len(DATASETS)} زیرمجموعهٔ داده** است.
- رتبه‌بندی در هر زیرمجموعه از پایین به بالا انجام شد؛ مقدار عملکرد بالاتر رتبهٔ بهتر (کوچک‌تر) می‌گیرد و تساوی‌ها رتبهٔ میانگین می‌گیرند.
- Friedman با اصلاح تساوی‌ها و Nemenyi در سطح α = {ALPHA:.2f} محاسبه شدند.

## کنترل بازتولید مقالهٔ بیس‌لاین

برای ۱۴ روش اصلی مقاله، آزمون Friedman برابر **τF = {baseline_control['statistic']:.4f}** و CD برابر **{baseline_control_cd['critical_difference']:.4f}** بازتولید شد؛ مقاله به‌ترتیب `10.0433` و `3.6227` گزارش کرده است.

- انطباق Friedman در حد ۰٫۰۰۱: {'بله' if reproduction['friedman_reproduced_within_0_001'] else 'خیر'}
- انطباق CD در حد ۰٫۰۰۱: {'بله' if reproduction['cd_reproduced_within_0_001'] else 'خیر'}
- ضریب اصلاح تساوی: {baseline_control['tie_correction']:.10f}

## نتیجهٔ اصلی: ROC AUC

- Friedman: **τF({roc['friedman']['df1']}, {roc['friedman']['df2']}) = {roc['friedman']['statistic']:.4f}**, p {p_text(roc['friedman']['p_value'])}؛ فرض صفرِ برابری همهٔ روش‌ها {'رد می‌شود' if roc['friedman']['p_value'] < ALPHA else 'رد نمی‌شود'}.
- Nemenyi: qα = {roc['nemenyi']['q_alpha']:.4f} و **CD = {roc['nemenyi']['critical_difference']:.4f}**.
- رتبهٔ میانگین `3WNCROD-FW`: **{roc_new:.4f}**، رتبهٔ **{roc_position} از {len(ALL_METHODS)}**.
- بر اساس معیار CD، تفاوت معنادار با: **{'; '.join(roc['significant_against']) if roc['significant_against'] else 'هیچ روشی'}**.
- گروه Nemenyi شامل روش‌هایی که رتبهٔ میانگین آن‌ها با فاصلهٔ CD به `3WNCROD-FW` هم‌پوشانی دارد: **{method_group(roc_new, roc['nemenyi']['critical_difference'], roc_average)}**.

## نتیجهٔ تکمیلی: AP

- Friedman: **τF({ap['friedman']['df1']}, {ap['friedman']['df2']}) = {ap['friedman']['statistic']:.4f}**, p {p_text(ap['friedman']['p_value'])}؛ فرض صفر {'رد می‌شود' if ap['friedman']['p_value'] < ALPHA else 'رد نمی‌شود'}.
- Nemenyi: qα = {ap['nemenyi']['q_alpha']:.4f} و **CD = {ap['nemenyi']['critical_difference']:.4f}**.
- رتبهٔ میانگین `3WNCROD-FW`: **{ap_new:.4f}**، رتبهٔ **{ap_position} از {len(ALL_METHODS)}**.
- بر اساس معیار CD، تفاوت معنادار با: **{'; '.join(ap['significant_against']) if ap['significant_against'] else 'هیچ روشی'}**.
- گروه Nemenyi شامل: **{method_group(ap_new, ap['nemenyi']['critical_difference'], ap_average)}**.

## میانگین رتبه‌ها در ROC AUC

| رتبهٔ میانگین | روش |
|---:|---|
"""
    for rank, (method, value) in enumerate(roc_average.items(), start=1):
        marker = " **(ایدهٔ شما)**" if method == NEW_METHOD else ""
        report += f"| {rank} | {method}{marker} | {value:.4f} |\n"

    report += """

## تفسیر آماری

Nemenyi آزمونی همگانی (omnibus) پس از آزمون Friedman است و «اختلاف معنادار» را با فاصلهٔ بیشتر از CD در رتبهٔ میانگین مشخص می‌کند؛ این آزمون به‌تنهایی اثبات نمی‌کند که روش برنده از همهٔ روش‌های دیگر بهتر است. نتیجهٔ اصلی مقاله بر ROC AUC متمرکز است، بنابراین تفسیر اصلی باید بر مبنای ROC AUC انجام شود و AP به‌عنوان تحلیل تکمیلی گزارش شود.

## فایل‌های خروجی

- `Friedman_Nemenyi_Summary.csv`: خلاصهٔ آزمون‌های اصلی.
- `Combined_Performance_Matrix_ROC_AUC.csv` و `Combined_Performance_Matrix_AP.csv`: ماتریس مقادیر ۱۵ روش.
- `Per_Dataset_Ranks_ROC_AUC.csv` و `Per_Dataset_Ranks_AP.csv`: رتبه‌های هر زیرمجموعه.
- `Average_Ranks_ROC_AUC.csv` و `Average_Ranks_AP.csv`: رتبه‌های میانگین.
- `Pairwise_Nemenyi_ROC_AUC.csv` و `Pairwise_Nemenyi_AP.csv`: نتیجهٔ تمام زوج‌های روش.
- `CD_Diagram_ROC_AUC.png/pdf` و `CD_Diagram_AP.png/pdf`: نمودارهای Critical Difference.
- `Analysis_Manifest.json`: نسخهٔ کتابخانه‌ها، پارامترها و کنترل بازتولید مقاله.
- `run_friedman_nemenyi.py`: اسکریپت کامل و بازتولیدپذیر.
"""
    (OUTPUT_DIR / "Friedman_Nemenyi_Report.md").write_text(report, encoding="utf-8")

    print("Friedman / Nemenyi analysis complete.")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Baseline control: tauF={baseline_control['statistic']:.4f}, CD={baseline_control_cd['critical_difference']:.4f}")
    for row in summary_rows:
        print(
            f"{row['Metric']}: tauF={row['Friedman_Statistic']:.4f}, p={row['Friedman_p_value']:.6g}, "
            f"CD={row['Nemenyi_CD']:.4f}, FW rank={row['FeatureWise_Average_Rank']:.4f} "
            f"({row['FeatureWise_Rank_Among_15']}/{len(ALL_METHODS)})"
        )


if __name__ == "__main__":
    main()
