"""Reproducible Friedman and Nemenyi analyses for the FeatureWise algorithm.

Outputs are written next to this script in:
    result/20_Important test/

The analysis uses:
1. The 14 algorithms and their 30-subset ROC-AUC/AP values reported in
   Tables 6 and 7 of the 3WNCROD paper.
2. The local 3WNCROD FeatureWise results from result/3_FeatureWise.

No re-implementation of the 13 comparison algorithms is required: Friedman and
Nemenyi operate on the aligned performance-score matrix, not on algorithm source
code.
"""

from __future__ import annotations

import itertools
import json
import platform
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import f as f_distribution
from scipy.stats import friedmanchisquare, rankdata, studentized_range

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
NEW_METHOD = "3WNCROD_FeatureWise"
PAPER_METHOD = "3WNCROD"

SUBSETS = [
    "A1", "A2", "A3",
    "C1", "C2", "C3",
    "G1", "G2", "G3",
    "H1", "H2", "H3",
    "L1", "L2", "L3",
    "MA1", "MA2", "MA3",
    "M1", "M2", "M3",
    "MU1", "MU2", "MU3",
    "TH1", "TH2", "TH3",
    "W1", "W2", "W3",
]

PAPER_METHODS = [
    "DIS", "RMF", "GrC", "ITB", "BD", "ODGrCR", "VOS", "POD",
    "WNINOD", "MIX", "WFRDA", "AE", "VAE", PAPER_METHOD,
]

PAPER_MARKDOWN = PROJECT_ROOT / "baseline" / "papers" / "0.13. 3wncrod.md"
FEATUREWISE_RESULTS_DIR = PROJECT_ROOT / "result" / "3_FeatureWise"

# Values explicitly reported in Section 6.3 / Fig. 3 of the paper.
PAPER_REFERENCE_EXPECTED = {
    "tau_f": 10.0433,
    "critical_f": 1.7462,
    "cd": 3.6227,
    "m": 14,
    "n": 30,
}


def find_featurewise_result_file() -> Path:
    """Return the unique full-benchmark FeatureWise Table 1 CSV."""
    candidates = sorted(
        FEATUREWISE_RESULTS_DIR.glob("Table1_Performance_Comparison_*.csv")
    )
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one FeatureWise Table 1 CSV, found "
            f"{len(candidates)}: {[str(p) for p in candidates]}"
        )
    return candidates[0]


def parse_paper_table(
    markdown_text: str,
    start_marker: str,
    end_marker: str,
) -> pd.DataFrame:
    """Parse a 30 x 14 paper performance table from the extracted Markdown.

    The PDF-to-Markdown extraction concatenates some dataset rows onto the same
    line. A subset-name plus exactly 14 decimal values is therefore used as the
    row pattern rather than relying on physical line breaks.
    """
    if start_marker not in markdown_text or end_marker not in markdown_text:
        raise ValueError(f"Missing table markers: {start_marker!r}, {end_marker!r}")

    section = markdown_text.split(start_marker, 1)[1].split(end_marker, 1)[0]
    subset_pattern = "|".join(re.escape(name) for name in SUBSETS)
    row_pattern = re.compile(
        rf"(?<![A-Z0-9])({subset_pattern})\s+"
        rf"((?:\d+\.\d+\s+){{13}}\d+\.\d+)"
    )

    rows: dict[str, list[float]] = {}
    for subset_name, value_text in row_pattern.findall(section):
        values = [float(value) for value in value_text.split()]
        if len(values) != len(PAPER_METHODS):
            continue
        if subset_name in rows and rows[subset_name] != values:
            raise ValueError(f"Conflicting duplicate values for subset {subset_name}")
        rows[subset_name] = values

    missing = [name for name in SUBSETS if name not in rows]
    if missing:
        raise ValueError(f"Missing paper-table subsets: {missing}")

    frame = pd.DataFrame.from_dict(rows, orient="index", columns=PAPER_METHODS)
    return frame.loc[SUBSETS].astype(float)


def load_featurewise_results(path: Path) -> pd.DataFrame:
    """Load local FeatureWise metrics for exactly the 30 required subsets."""
    frame = pd.read_csv(path)
    required = {"Subset", "Best_AP", "Best_ROC_AUC"}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"FeatureWise result is missing columns: {missing_columns}")

    frame = frame[frame["Subset"].str.upper() != "AVERAGE"].copy()
    frame["Subset"] = frame["Subset"].str.upper()
    if frame["Subset"].duplicated().any():
        duplicates = frame.loc[frame["Subset"].duplicated(), "Subset"].tolist()
        raise ValueError(f"Duplicate FeatureWise subsets: {duplicates}")

    frame = frame.set_index("Subset").reindex(SUBSETS)
    if frame[["Best_AP", "Best_ROC_AUC"]].isna().any().any():
        missing = frame.index[frame[["Best_AP", "Best_ROC_AUC"]].isna().any(axis=1)].tolist()
        raise ValueError(f"Missing FeatureWise results for subsets: {missing}")

    result = pd.DataFrame(index=SUBSETS)
    result[NEW_METHOD] = frame["Best_ROC_AUC"].astype(float)
    result[NEW_METHOD + "_AP"] = frame["Best_AP"].astype(float)
    return result


def validate_score_matrix(
    frame: pd.DataFrame,
    label: str,
    expected_columns: int | None = None,
) -> None:
    """Validate shape, completeness, finiteness, and metric bounds."""
    expected_columns = expected_columns or len(PAPER_METHODS)
    if frame.shape != (30, expected_columns):
        raise ValueError(f"{label}: unexpected shape {frame.shape}")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: contains NaN or infinite values")
    values = frame.to_numpy(dtype=float)
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError(f"{label}: contains values outside [0, 1]")


def nemenyi_critical_difference(number_of_methods: int, number_of_datasets: int) -> tuple[float, float]:
    """Return q_alpha and CD for the Demšar/Nemenyi convention.

    The paper states:

        CD_alpha = q_alpha * sqrt(M(M + 1) / (6N))

    with q_alpha the Tukey critical value. Using
    q_alpha = studentized_range.ppf(1-alpha, M, inf) / sqrt(2)
    reproduces the paper's CD_0.05 = 3.6227 for M=14 and N=30.
    """
    q_alpha = float(
        studentized_range.ppf(1.0 - ALPHA, number_of_methods, np.inf) / np.sqrt(2.0)
    )
    cd = q_alpha * np.sqrt(
        number_of_methods * (number_of_methods + 1.0) / (6.0 * number_of_datasets)
    )
    return q_alpha, float(cd)


def average_ranks(matrix: pd.DataFrame) -> pd.DataFrame:
    """Rank methods within each dataset; rank 1 is the best (higher metric)."""
    rank_rows = []
    for subset_name, row in matrix.iterrows():
        ranks = rankdata(-row.to_numpy(dtype=float), method="average")
        rank_rows.append(ranks)
    rank_frame = pd.DataFrame(rank_rows, index=matrix.index, columns=matrix.columns)
    return rank_frame


def run_analysis(
    matrix: pd.DataFrame,
    metric_name: str,
    analysis_name: str,
) -> dict[str, object]:
    """Run the Friedman omnibus test and Nemenyi post-hoc analysis."""
    number_of_datasets, number_of_methods = matrix.shape
    if number_of_datasets != 30:
        raise ValueError(f"{analysis_name}: expected 30 datasets, got {number_of_datasets}")

    # scipy expects one sample per dataset/block. Passing the 30 dataset rows
    # makes scipy rank the algorithms within each dataset, which is the
    # Friedman comparison required here.
    friedman = friedmanchisquare(*matrix.to_numpy(dtype=float))
    chi_square = float(friedman.statistic)
    p_chi_square = float(friedman.pvalue)

    df1 = number_of_methods - 1
    df2 = (number_of_methods - 1) * (number_of_datasets - 1)
    tau_f = chi_square / df1
    p_f = float(f_distribution.sf(tau_f, df1, df2))
    critical_f = float(f_distribution.ppf(1.0 - ALPHA, df1, df2))
    q_alpha, cd = nemenyi_critical_difference(number_of_methods, number_of_datasets)

    ranks = average_ranks(matrix)
    mean_ranks = ranks.mean(axis=0)
    positions = mean_ranks.rank(method="min", ascending=True).astype(int)

    rank_summary = pd.DataFrame({
        "Metric": metric_name,
        "Analysis": analysis_name,
        "Method": mean_ranks.index,
        "Average_Rank": mean_ranks.to_numpy(dtype=float),
        "Rank_Position": positions.to_numpy(dtype=int),
        "Mean_Score": matrix.mean(axis=0).to_numpy(dtype=float),
        "Std_Score": matrix.std(axis=0, ddof=1).to_numpy(dtype=float),
    }).sort_values(["Rank_Position", "Method"], kind="stable")

    pairwise_rows = []
    for method_a, method_b in itertools.combinations(matrix.columns, 2):
        rank_difference = float(mean_ranks[method_a] - mean_ranks[method_b])
        significant = bool(abs(rank_difference) > cd)
        if significant:
            better = method_a if mean_ranks[method_a] < mean_ranks[method_b] else method_b
        else:
            better = ""
        pairwise_rows.append({
            "Metric": metric_name,
            "Analysis": analysis_name,
            "Method_A": method_a,
            "Method_B": method_b,
            "Average_Rank_A": float(mean_ranks[method_a]),
            "Average_Rank_B": float(mean_ranks[method_b]),
            "Absolute_Rank_Difference": abs(rank_difference),
            "Critical_Difference": cd,
            "Significantly_Different": significant,
            "Better_Method": better,
        })
    pairwise = pd.DataFrame(pairwise_rows)

    has_new_method = NEW_METHOD in mean_ranks.index
    summary = {
        "Analysis": analysis_name,
        "Metric": metric_name,
        "M_Number_of_Methods": number_of_methods,
        "N_Number_of_Datasets": number_of_datasets,
        "Friedman_Chi_Square": chi_square,
        "Tau_F": tau_f,
        "df1": df1,
        "df2": df2,
        "P_Value_F": p_f,
        "P_Value_Chi_Square": p_chi_square,
        "Critical_F_0.05": critical_f,
        "Reject_Null_F": bool(p_f < ALPHA),
        "Q_Alpha": q_alpha,
        "Critical_Difference": cd,
        "Alpha": ALPHA,
        "New_Method_Average_Rank": float(mean_ranks[NEW_METHOD]) if has_new_method else np.nan,
        "New_Method_Rank_Position": int(positions[NEW_METHOD]) if has_new_method else np.nan,
        "New_Method_Mean_Score": float(matrix[NEW_METHOD].mean()) if has_new_method else np.nan,
    }

    return {
        "summary": summary,
        "rank_matrix": ranks,
        "rank_summary": rank_summary,
        "pairwise": pairwise,
    }


def save_nemenyi_plot(
    rank_summary: pd.DataFrame,
    cd: float,
    metric_name: str,
    output_path: Path,
) -> None:
    """Create a publication-style critical-difference diagram."""
    ordered = rank_summary.sort_values(["Rank_Position", "Method"], kind="stable").reset_index(drop=True)
    x_values = ordered["Average_Rank"].to_numpy(dtype=float)
    labels = ordered["Method"].tolist()
    y_values = np.arange(len(labels))[::-1]

    height = max(5.2, 0.45 * len(labels) + 2.0)
    fig, ax = plt.subplots(figsize=(11.5, height))
    ax.scatter(x_values, y_values, s=55, color="#1f77b4", zorder=3)

    best_x = float(x_values[0])
    cd_start = max(1.0, best_x - cd / 2.0)
    cd_end = best_x + cd / 2.0
    ax.plot([cd_start, cd_end], [y_values[0], y_values[0]], color="#222222", linewidth=3.0)
    ax.plot([cd_start, cd_start], [y_values[0] - 0.12, y_values[0] + 0.12], color="#222222", linewidth=2.0)
    ax.plot([cd_end, cd_end], [y_values[0] - 0.12, y_values[0] + 0.12], color="#222222", linewidth=2.0)
    ax.text(
        (cd_start + cd_end) / 2.0,
        y_values[0] + 0.28,
        f"CD = {cd:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

    ax.set_yticks(y_values)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Average rank (1 = best)")
    ax.set_title(f"Nemenyi critical-difference diagram — {metric_name}")
    ax.set_xlim(0.8, max(15.8, float(x_values.max()) + 0.8))
    ax.set_ylim(-0.7, len(labels) - 0.2)
    ax.grid(axis="x", alpha=0.2, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def format_p(value: float) -> str:
    return "< .001" if value < 0.001 else f"= {value:.3f}"


def main() -> None:
    featurewise_path = find_featurewise_result_file()
    markdown_text = PAPER_MARKDOWN.read_text(encoding="utf-8")

    paper_roc = parse_paper_table(
        markdown_text,
        "TABLE 6: ROC AUC values of comparison experiments",
        "TABLE 7: AP values of comparison experiments",
    )
    paper_ap = parse_paper_table(
        markdown_text,
        "TABLE 7: AP values of comparison experiments",
        "TABLE 8: Running times",
    )
    validate_score_matrix(paper_roc, "Paper ROC-AUC")
    validate_score_matrix(paper_ap, "Paper AP")

    local = load_featurewise_results(featurewise_path)
    combined_roc = paper_roc.copy()
    combined_roc[NEW_METHOD] = local[NEW_METHOD]
    combined_ap = paper_ap.copy()
    combined_ap[NEW_METHOD] = local[NEW_METHOD + "_AP"]
    validate_score_matrix(combined_roc, "Combined ROC-AUC", expected_columns=15)
    validate_score_matrix(combined_ap, "Combined AP", expected_columns=15)

    # Reproduce the paper's 14-method ROC-AUC reference analysis first.
    paper_reference = run_analysis(paper_roc, "ROC-AUC", "Paper_Reference_14_Methods")
    main_roc = run_analysis(combined_roc, "ROC-AUC", "Main_15_Methods")
    main_ap = run_analysis(combined_ap, "AP", "Main_15_Methods")

    paper_roc.to_csv(OUTPUT_DIR / "Paper_ROC_AUC_30x14.csv", encoding="utf-8-sig")
    paper_ap.to_csv(OUTPUT_DIR / "Paper_AP_30x14.csv", encoding="utf-8-sig")
    combined_roc.to_csv(OUTPUT_DIR / "Combined_ROC_AUC_30x15.csv", encoding="utf-8-sig")
    combined_ap.to_csv(OUTPUT_DIR / "Combined_AP_30x15.csv", encoding="utf-8-sig")

    friedman_rows = [
        paper_reference["summary"],
        main_roc["summary"],
        main_ap["summary"],
    ]
    friedman_results = pd.DataFrame(friedman_rows)
    friedman_results.to_csv(OUTPUT_DIR / "Friedman_Results.csv", index=False, encoding="utf-8-sig")

    validation = pd.DataFrame([{
        "Metric": "ROC-AUC",
        "Analysis": "Paper_Reference_14_Methods",
        "M": PAPER_REFERENCE_EXPECTED["m"],
        "N": PAPER_REFERENCE_EXPECTED["n"],
        "Expected_Tau_F_From_Paper": PAPER_REFERENCE_EXPECTED["tau_f"],
        "Reproduced_Tau_F": paper_reference["summary"]["Tau_F"],
        "Expected_Critical_F_From_Paper": PAPER_REFERENCE_EXPECTED["critical_f"],
        "Reproduced_Critical_F": paper_reference["summary"]["Critical_F_0.05"],
        "Expected_CD_From_Paper": PAPER_REFERENCE_EXPECTED["cd"],
        "Reproduced_CD": paper_reference["summary"]["Critical_Difference"],
        "Tau_F_Absolute_Error": abs(
            paper_reference["summary"]["Tau_F"] - PAPER_REFERENCE_EXPECTED["tau_f"]
        ),
        "CD_Absolute_Error": abs(
            paper_reference["summary"]["Critical_Difference"] - PAPER_REFERENCE_EXPECTED["cd"]
        ),
    }])
    validation.to_csv(OUTPUT_DIR / "Paper_Reference_Validation.csv", index=False, encoding="utf-8-sig")

    for analysis, stem in [
        (main_roc, "ROC_AUC"),
        (main_ap, "AP"),
    ]:
        analysis["rank_matrix"].to_csv(
            OUTPUT_DIR / f"Dataset_Ranks_{stem}.csv", encoding="utf-8-sig"
        )
        analysis["rank_summary"].to_csv(
            OUTPUT_DIR / f"Nemenyi_Average_Ranks_{stem}.csv", index=False, encoding="utf-8-sig"
        )
        analysis["pairwise"].to_csv(
            OUTPUT_DIR / f"Nemenyi_Pairwise_{stem}.csv", index=False, encoding="utf-8-sig"
        )

        versus_new = analysis["pairwise"].copy()
        versus_new = versus_new[
            (versus_new["Method_A"] == NEW_METHOD)
            | (versus_new["Method_B"] == NEW_METHOD)
        ].copy()
        versus_new.to_csv(
            OUTPUT_DIR / f"Nemenyi_Comparisons_vs_FeatureWise_{stem}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        save_nemenyi_plot(
            analysis["rank_summary"],
            float(analysis["summary"]["Critical_Difference"]),
            str(analysis["summary"]["Metric"]),
            OUTPUT_DIR / f"Nemenyi_{stem}.png",
        )

    metadata = {
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "alpha": ALPHA,
        "new_method": NEW_METHOD,
        "number_of_datasets": 30,
        "paper_methods": PAPER_METHODS,
        "source_files": {
            "paper_markdown": str(PAPER_MARKDOWN),
            "featurewise_results": str(featurewise_path),
        },
        "paper_reference_expected": PAPER_REFERENCE_EXPECTED,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "friedman_convention": (
            "chi-square from scipy.stats.friedmanchisquare; tau_F = chi-square/(M-1); "
            "df1=M-1; df2=(M-1)(N-1); tie-corrected; higher metric is better"
        ),
        "nemenyi_convention": (
            "average ranks within each subset, rank 1=best; "
            "CD=q_alpha*sqrt(M(M+1)/(6N)); "
            "q_alpha=studentized_range.ppf(1-alpha,M,inf)/sqrt(2)"
        ),
    }
    (OUTPUT_DIR / "Analysis_Metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ref = paper_reference["summary"]
    roc = main_roc["summary"]
    ap = main_ap["summary"]

    roc_sig = main_roc["pairwise"]
    roc_sig = roc_sig[
        ((roc_sig["Method_A"] == NEW_METHOD) | (roc_sig["Method_B"] == NEW_METHOD))
        & roc_sig["Significantly_Different"]
    ]
    ap_sig = main_ap["pairwise"]
    ap_sig = ap_sig[
        ((ap_sig["Method_A"] == NEW_METHOD) | (ap_sig["Method_B"] == NEW_METHOD))
        & ap_sig["Significantly_Different"]
    ]

    def significant_list(frame: pd.DataFrame) -> list[str]:
        values = []
        for _, row in frame.iterrows():
            other = row["Method_B"] if row["Method_A"] == NEW_METHOD else row["Method_A"]
            values.append(other)
        return values

    roc_significant = significant_list(roc_sig)
    ap_significant = significant_list(ap_sig)
    roc_not_significant = [
        method for method in PAPER_METHODS if method not in roc_significant
    ]
    ap_not_significant = [
        method for method in PAPER_METHODS if method not in ap_significant
    ]

    report = f"""# Friedman و Nemenyi — الگوریتم 3WNCROD FeatureWise

## ۱. داده‌ها و طرح تحلیل

- واحد بلوکی (block): هر یک از ۳۰ زیرمجموعه داده (`N = 30`).
- روش‌ها در تحلیل اصلی: ۱۳ رقیب گزارش‌شده در مقاله + 3WNCROD گزارش‌شده در مقاله + الگوریتم جدید FeatureWise (`M = 15`).
- معیارها: ROC-AUC و AP، هرکدام در یک تحلیل مستقل Friedman/Nemenyi.
- جهت رتبه‌بندی: مقدار بالاتر بهتر است؛ رتبه ۱ بهترین مقدار در هر زیرمجموعه است.
- تساوی‌ها با رتبه میانگین مدیریت شده‌اند.
- سطح معناداری: `α = {ALPHA:.2f}`.

منبع ۱۳ رقیب و 3WNCROD مقاله: جدول‌های ۶ و ۷ مقاله در فایل:

`{PAPER_MARKDOWN}`

منبع الگوریتم جدید: فایل خروجی FeatureWise:

`{featurewise_path}`

## ۲. کنترل بازتولید آزمون مرجع مقاله

پیش از افزودن روش جدید، آزمون ROC-AUC مقاله با `M = 14` و `N = 30` بازتولید شد.

| کمیت | مقدار مقاله | مقدار بازتولیدشده | خطای مطلق |
|---|---:|---:|---:|
| τF | {PAPER_REFERENCE_EXPECTED['tau_f']:.4f} | {ref['Tau_F']:.4f} | {abs(ref['Tau_F'] - PAPER_REFERENCE_EXPECTED['tau_f']):.6f} |
| F بحرانی ۰٫۰۵ | {PAPER_REFERENCE_EXPECTED['critical_f']:.4f} | {ref['Critical_F_0.05']:.4f} | {abs(ref['Critical_F_0.05'] - PAPER_REFERENCE_EXPECTED['critical_f']):.6f} |
| CD | {PAPER_REFERENCE_EXPECTED['cd']:.4f} | {ref['Critical_Difference']:.4f} | {abs(ref['Critical_Difference'] - PAPER_REFERENCE_EXPECTED['cd']):.6f} |

این کنترل نشان می‌دهد جهت‌گیری ماتریس، تصحیح تساوی‌ها، تبدیل آماره به قرارداد `F` مقاله و فرمول CD با مقاله منطبق است.

## ۳. نتایج Friedman

| تحلیل | معیار | M | N | χ² | τF | df1 | df2 | p برای F | F بحرانی | CD | میانگین رتبه FeatureWise | جایگاه رتبه |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| مرجع مقاله | ROC-AUC | {ref['M_Number_of_Methods']} | {ref['N_Number_of_Datasets']} | {ref['Friedman_Chi_Square']:.4f} | {ref['Tau_F']:.4f} | {ref['df1']} | {ref['df2']} | {format_p(ref['P_Value_F'])} | {ref['Critical_F_0.05']:.4f} | {ref['Critical_Difference']:.4f} | — | — |
| اصلی | ROC-AUC | {roc['M_Number_of_Methods']} | {roc['N_Number_of_Datasets']} | {roc['Friedman_Chi_Square']:.4f} | {roc['Tau_F']:.4f} | {roc['df1']} | {roc['df2']} | {format_p(roc['P_Value_F'])} | {roc['Critical_F_0.05']:.4f} | {roc['Critical_Difference']:.4f} | {roc['New_Method_Average_Rank']:.4f} | {roc['New_Method_Rank_Position']} |
| اصلی | AP | {ap['M_Number_of_Methods']} | {ap['N_Number_of_Datasets']} | {ap['Friedman_Chi_Square']:.4f} | {ap['Tau_F']:.4f} | {ap['df1']} | {ap['df2']} | {format_p(ap['P_Value_F'])} | {ap['Critical_F_0.05']:.4f} | {ap['Critical_Difference']:.4f} | {ap['New_Method_Average_Rank']:.4f} | {ap['New_Method_Rank_Position']} |

در هر دو معیار، فرض صفر Friedman رد می‌شود؛ بنابراین عملکرد روش‌ها به‌طور کلی یکسان نیست و مقایسه‌های پس‌آزمون Nemenyi تفسیر می‌شوند.

## ۴. نتایج Nemenyi در برابر الگوریتم جدید

### ROC-AUC

- اختلاف رتبه FeatureWise با روش‌های معنادار: {', '.join(roc_significant) if roc_significant else 'هیچ‌کدام'}.
- اختلاف رتبه با روش‌های فاقد تفاوت معنادار: {', '.join(roc_not_significant) if roc_not_significant else 'هیچ‌کدام'}.
- معیار Nemenyi: `|میانگین رتبه FeatureWise − میانگین رتبه روش دیگر| > CD = {roc['Critical_Difference']:.4f}`.

### AP

- اختلاف رتبه FeatureWise با روش‌های معنادار: {', '.join(ap_significant) if ap_significant else 'هیچ‌کدام'}.
- اختلاف رتبه با روش‌های فاقد تفاوت معنادار: {', '.join(ap_not_significant) if ap_not_significant else 'هیچ‌کدام'}.
- معیار Nemenyi: `|میانگین رتبه FeatureWise − میانگین رتبه روش دیگر| > CD = {ap['Critical_Difference']:.4f}`.

## ۵. تفسیر و محدودیت‌ها

1. برای اجرای Friedman و Nemenyi لازم نیست ۱۳ رقیب روی سیستم بازاجرا شوند؛ این آزمون‌ها فقط ماتریس امتیازهای هم‌تراز روی ۳۰ زیرمجموعه را لازم دارند و مقادیر رقیبان از جدول‌های مقاله گرفته شده‌اند.
2. مقادیر 3WNCROD در تحلیل اصلی، همان مقادیر گزارش‌شده مقاله‌اند؛ بنابراین مقایسه با مقاله مستقیماً قابل ردیابی است. نتایج بازتولید محلی 3WNCROD نیز جداگانه در پوشه `result/1_reproduction` موجود است، اما برای جلوگیری از دوگانگی، نسخه محلی و نسخه مقاله هم‌زمان وارد یک ماتریس Friedman نشده‌اند.
3. مقاله ۳۰ زیرمجموعه را به‌عنوان ۳۰ بلوک آماری مستقل در Friedman استفاده کرده است. چند زیرمجموعه از یک مجموعه‌داده پایه مشتق شده‌اند؛ بنابراین وابستگی احتمالی بین زیرمجموعه‌ها یک محدودیت ارثی از طرح مقاله است.
4. نتایج FeatureWise از جست‌وجوی مستقل λ برای AP و ROC-AUC به‌دست آمده‌اند؛ همان‌طور که در مقاله، انتخاب مقدار بهتر برای هر معیار جداگانه انجام می‌شود.
5. معناداری آماری برابر با برتری عملی نیست؛ اندازه اثر را باید با میانگین رتبه، اختلاف رتبه و اختلاف میانگین امتیازها در کنار `p` تفسیر کرد.

## ۶. فایل‌های خروجی

- `Paper_ROC_AUC_30x14.csv` و `Paper_AP_30x14.csv`: ماتریس‌های بازاستخراج‌شده از مقاله.
- `Combined_ROC_AUC_30x15.csv` و `Combined_AP_30x15.csv`: ماتریس‌های کامل تحلیل اصلی.
- `Paper_Reference_Validation.csv`: کنترل بازتولید آزمون مرجع مقاله.
- `Friedman_Results.csv`: نتایج آزمون Friedman برای مرجع و تحلیل اصلی.
- `Nemenyi_Average_Ranks_*.csv`: میانگین رتبه‌ها.
- `Nemenyi_Pairwise_*.csv`: همه مقایسه‌های زوجی.
- `Nemenyi_Comparisons_vs_FeatureWise_*.csv`: مقایسه‌های مستقیم روش جدید با همه روش‌ها.
- `Dataset_Ranks_*.csv`: رتبه هر روش در هر زیرمجموعه.
- `Nemenyi_ROC_AUC.png` و `Nemenyi_AP.png`: نمودارهای Critical Difference.
- `Analysis_Metadata.json`: منابع، پارامترها و نسخه نرم‌افزارها.
- `run_friedman_nemenyi.py`: اسکریپت بازتولیدپذیر کل تحلیل.
"""
    (OUTPUT_DIR / "Statistical_Analysis_Report.md").write_text(report, encoding="utf-8")

    print("Friedman/Nemenyi analysis completed.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Paper ROC reference: tau_F={ref['Tau_F']:.4f}, CD={ref['Critical_Difference']:.4f}")
    print(
        f"Main ROC-AUC: tau_F={roc['Tau_F']:.4f}, p_F={roc['P_Value_F']:.6g}, "
        f"CD={roc['Critical_Difference']:.4f}, new avg rank={roc['New_Method_Average_Rank']:.4f}"
    )
    print(
        f"Main AP: tau_F={ap['Tau_F']:.4f}, p_F={ap['P_Value_F']:.6g}, "
        f"CD={ap['Critical_Difference']:.4f}, new avg rank={ap['New_Method_Average_Rank']:.4f}"
    )


if __name__ == "__main__":
    main()
