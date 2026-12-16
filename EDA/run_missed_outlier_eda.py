"""
EDA/run_missed_outlier_eda.py
-----------------------------
Complementary Exploratory Data Analysis comparing DETECTED vs MISSED outliers
from ``result/3_FeatureWise/outliers/`` against normal samples, including
3WNCROD-specific mechanism diagnostics (POS/NIB/NEB, NOM thresholds, local
neighborhood density hit/|X|, and per-feature separation).

Outputs are written to ``EDA/missed_outliers/`` without modifying any existing
EDA or dataset files.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset
from data_loaders.criteria import SUBSET_REGISTRY

OUTLIERS_DIR = PROJECT_ROOT / "result" / "3_FeatureWise" / "outliers"
TABLE1_GLOB = "Table1_Performance_Comparison_*.csv"
OUT_DIR = PROJECT_ROOT / "EDA" / "missed_outliers"
SUBSETS_OUT_DIR = OUT_DIR / "subsets"


def parse_lambda_str(s: str, m: int) -> np.ndarray:
    """Parse '[1.0,2.3,...]' or '-' into a float64 array of length m."""
    if not isinstance(s, str) or s.strip() in ("", "-", "nan"):
        return np.ones(m, dtype=np.float64)
    vals = ast.literal_eval(s.strip())
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size != m:
        return np.ones(m, dtype=np.float64)
    return arr


def load_table1_lambdas() -> pd.DataFrame:
    """Load Table 1 from result/3_FeatureWise to get Best_Lambda_AP/ROC."""
    matches = sorted((PROJECT_ROOT / "result" / "3_FeatureWise").glob(TABLE1_GLOB))
    if not matches:
        raise FileNotFoundError("Could not find Table1_Performance_Comparison_*.csv in result/3_FeatureWise")
    df = pd.read_csv(matches[0])
    return df[df["Subset"] != "Average"].copy()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size between two 1D arrays."""
    if x.size == 0 or y.size == 0:
        return float("nan")
    # Vectorized pairwise comparison
    diff = x[:, None] - y[None, :]
    gt = np.sum(diff > 0)
    lt = np.sum(diff < 0)
    return float((gt - lt) / (x.size * y.size))


def compute_wncrod_diagnostics(
    data_raw: np.ndarray,
    X_tem: np.ndarray,
    lam_vec: np.ndarray,
    target_indices_in_X: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute exact 3WNCROD internal quantities for selected objects in X.

    Parameters
    ----------
    data_raw : (n, m) float64
    X_tem : (n_X,) int
    lam_vec : (m,) float64
    target_indices_in_X : (k,) int  positions inside X_tem (0 .. n_X - 1)
    """
    n, m = data_raw.shape
    n_X = X_tem.size
    in_X = np.zeros(n, dtype=bool)
    in_X[X_tem] = True
    C_idx = np.flatnonzero(~in_X)

    D1, D2, D3 = m / 3.0, m / 2.0, 0.9 * m
    delta = np.zeros(m, dtype=np.float64)
    ID = np.all(data_raw <= 1.0, axis=0)
    if ID.any():
        delta[ID] = np.std(data_raw[:, ID], axis=0) / lam_vec[ID]

    VX = data_raw[X_tem]  # (n_X, m)
    VC = data_raw[C_idx]  # (n_C, m)
    VT = VX[target_indices_in_X]  # (k, m)
    k = VT.shape[0]

    # POS[t, j]: True if target t has NO neighbor in ¬X on attribute j
    pos_mat = np.ones((k, m), dtype=bool)
    if VC.shape[0] > 0:
        for j in range(m):
            # Chunked over VC if large
            d_out = np.abs(VT[:, j : j + 1] - VC[:, j][None, :])
            has_out = np.any(d_out <= delta[j], axis=1)
            pos_mat[:, j] = ~has_out

    nib_mat = ~pos_mat
    in_neb = np.all(nib_mat, axis=1)
    pos_frac = np.mean(pos_mat, axis=1)

    # Pairwise match count between target rows and all X rows
    cnt = np.zeros((k, n_X), dtype=np.int32)
    hit = np.zeros((k, m), dtype=np.float64)
    for j in range(m):
        match = np.abs(VT[:, j : j + 1] - VX[:, j][None, :]) <= delta[j]
        hit[:, j] = np.sum(match, axis=1)
        cnt += match.astype(np.int32)

    nom = m - cnt  # (k, n_X)
    hit_frac = hit / float(n_X)
    weight = 1.0 - np.sqrt(hit_frac)  # (k, m)

    return {
        "pos_frac": pos_frac,
        "in_neb": in_neb.astype(int),
        "mean_hit_frac": np.mean(hit_frac, axis=1),
        "mean_weight": np.mean(weight, axis=1),
        "nom_le_d1_frac": np.mean(nom <= D1, axis=1),
        "nom_ge_d2_frac": np.mean(nom >= D2, axis=1),
        "nom_ge_d3_frac": np.mean(nom >= D3, axis=1),
        "mean_nom_frac": np.mean(nom / float(m), axis=1),
    }


def analyze_subset_metric(
    sub_name: str,
    metric: str,
    lam_vec: np.ndarray,
    best_score: float,
) -> Tuple[Dict, List[Dict], pd.DataFrame]:
    """Run missed-vs-detected EDA for one (subset, metric) pair."""
    _, y, X_tem = load_subset(sub_name, validate=False)
    mat_file = SUBSET_REGISTRY[sub_name]["mat_file"]
    mat_path = PROJECT_ROOT / "baseline" / "datasets" / mat_file
    data_raw = scipy.io.loadmat(str(mat_path))["trandata"][:, :-1].astype(np.float64)
    n, m = data_raw.shape
    is_num = np.all(data_raw <= 1.0, axis=0)

    det_df = pd.read_csv(OUTLIERS_DIR / f"{sub_name}_{metric}_detected.csv")
    mis_df = pd.read_csv(OUTLIERS_DIR / f"{sub_name}_{metric}_missed.csv")

    det_idx = det_df["dataset_row_index"].to_numpy(dtype=int)
    mis_idx = mis_df["dataset_row_index"].to_numpy(dtype=int)

    y_X = y[X_tem]
    normal_idx = X_tem[y_X == 0]
    X_normal = data_raw[normal_idx]
    X_all_X = data_raw[X_tem]

    # Map dataset_row_index -> position in X_tem
    row_to_xpos = {int(r): pos for pos, r in enumerate(X_tem)}

    # Robust center & scale on normal samples in X
    med_norm = np.median(X_normal, axis=0)
    q25_norm = np.percentile(X_normal, 25, axis=0)
    q75_norm = np.percentile(X_normal, 75, axis=0)
    iqr_norm = q75_norm - q25_norm
    mad_norm = np.median(np.abs(X_normal - med_norm), axis=0)
    scale_rob = np.where(mad_norm > 1e-12, 1.4826 * mad_norm, np.std(X_normal, axis=0))
    scale_rob = np.where(scale_rob > 1e-12, scale_rob, 1.0)

    iqr_lo = q25_norm - 1.5 * iqr_norm
    iqr_hi = q75_norm + 1.5 * iqr_norm

    # Standardized features for distance metrics
    Z_normal = (X_normal - med_norm) / scale_rob
    Z_X = (X_all_X - med_norm) / scale_rob

    # Combine detected + missed for per-outlier diagnostics
    det_df_t = det_df.copy()
    det_df_t["status"] = "detected"
    mis_df_t = mis_df.copy()
    mis_df_t["status"] = "missed"
    out_df = pd.concat([det_df_t, mis_df_t], ignore_index=True)

    out_rows = out_df["dataset_row_index"].to_numpy(dtype=int)
    X_out = data_raw[out_rows]
    Z_out = (X_out - med_norm) / scale_rob

    # Distances to normal samples in X
    dists_to_norm = cdist(Z_out, Z_normal, metric="euclidean")
    sorted_d_norm = np.sort(dists_to_norm, axis=1)
    knn1_norm = sorted_d_norm[:, 0]
    k5 = min(5, sorted_d_norm.shape[1])
    knn5_norm = np.mean(sorted_d_norm[:, :k5], axis=1)

    # Exact duplicate / conflicting normal check (distance == 0 in raw space)
    raw_d_norm = cdist(X_out, X_normal, metric="chebyshev")
    has_conflicting_normal = np.min(raw_d_norm, axis=1) <= 1e-12

    # Distances to all X (excluding self)
    dists_to_X = cdist(Z_out, Z_X, metric="euclidean")
    sorted_d_X = np.sort(dists_to_X, axis=1)
    # first column is self (0)
    k5_x = min(6, sorted_d_X.shape[1])
    knn5_X = np.mean(sorted_d_X[:, 1:k5_x], axis=1) if k5_x > 1 else np.zeros(len(out_rows))

    # Centroid & marginal anomaly counts
    centroid_z_dist = np.linalg.norm(Z_out, axis=1)
    max_abs_z = np.max(np.abs(Z_out), axis=1)
    iqr_anom_mask = (X_out < iqr_lo[None, :]) | (X_out > iqr_hi[None, :])
    n_iqr_anom = np.sum(iqr_anom_mask, axis=1)
    frac_iqr_anom = n_iqr_anom / float(m)

    # 3WNCROD internal diagnostics
    target_xpos = np.array([row_to_xpos[int(r)] for r in out_rows], dtype=int)
    w_diag = compute_wncrod_diagnostics(data_raw, X_tem, lam_vec, target_xpos)

    diag_df = out_df.copy()
    diag_df["knn1_dist_normal"] = knn1_norm
    diag_df["knn5_dist_normal"] = knn5_norm
    diag_df["knn5_dist_X"] = knn5_X
    diag_df["centroid_z_dist"] = centroid_z_dist
    diag_df["max_abs_z"] = max_abs_z
    diag_df["n_iqr_anomalous_features"] = n_iqr_anom
    diag_df["frac_iqr_anomalous_features"] = frac_iqr_anom
    diag_df["has_conflicting_normal"] = has_conflicting_normal.astype(int)
    for k_name, arr in w_diag.items():
        diag_df[k_name] = arr

    SUBSETS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    diag_df.to_csv(SUBSETS_OUT_DIR / f"{sub_name}_{metric}_diagnostics.csv", index=False)

    # Normal baseline distances (for context)
    d_norm_self = cdist(Z_normal[: min(1000, len(Z_normal))], Z_normal, metric="euclidean")
    d_norm_self_sorted = np.sort(d_norm_self, axis=1)
    norm_knn1_med = float(np.median(d_norm_self_sorted[:, 1])) if d_norm_self_sorted.shape[1] > 1 else 0.0
    norm_knn5_med = float(np.median(np.mean(d_norm_self_sorted[:, 1:min(6, d_norm_self_sorted.shape[1])], axis=1)))

    det_mask = (diag_df["status"] == "detected").to_numpy()
    mis_mask = (diag_df["status"] == "missed").to_numpy()

    def safe_stat(arr, mask, fn):
        sub = arr[mask]
        return float(fn(sub)) if sub.size > 0 else float("nan")

    summary_row = {
        "subset": sub_name,
        "family": SUBSET_REGISTRY[sub_name]["csv_file"].split("_")[0],
        "metric": metric,
        "best_score": best_score,
        "n_samples_X": int(X_tem.size),
        "n_features": int(m),
        "n_numerical": int(np.sum(is_num)),
        "n_nominal": int(np.sum(~is_num)),
        "total_outliers": int(len(out_rows)),
        "n_detected": int(np.sum(det_mask)),
        "n_missed": int(np.sum(mis_mask)),
        "miss_rate": float(np.sum(mis_mask) / len(out_rows)) if len(out_rows) > 0 else 0.0,
        "normal_knn1_median": norm_knn1_med,
        "normal_knn5_median": norm_knn5_med,
        "det_knn1_median": safe_stat(knn1_norm, det_mask, np.median),
        "mis_knn1_median": safe_stat(knn1_norm, mis_mask, np.median),
        "det_knn5_median": safe_stat(knn5_norm, det_mask, np.median),
        "mis_knn5_median": safe_stat(knn5_norm, mis_mask, np.median),
        "det_centroid_z_median": safe_stat(centroid_z_dist, det_mask, np.median),
        "mis_centroid_z_median": safe_stat(centroid_z_dist, mis_mask, np.median),
        "det_max_abs_z_median": safe_stat(max_abs_z, det_mask, np.median),
        "mis_max_abs_z_median": safe_stat(max_abs_z, mis_mask, np.median),
        "det_iqr_anom_feat_median": safe_stat(n_iqr_anom, det_mask, np.median),
        "mis_iqr_anom_feat_median": safe_stat(n_iqr_anom, mis_mask, np.median),
        "det_camouflaged_0iqr_rate": safe_stat(n_iqr_anom == 0, det_mask, np.mean),
        "mis_camouflaged_0iqr_rate": safe_stat(n_iqr_anom == 0, mis_mask, np.mean),
        "mis_sparse_1to2iqr_rate": safe_stat((n_iqr_anom >= 1) & (n_iqr_anom <= 2), mis_mask, np.mean),
        "mis_conflicting_normal_rate": safe_stat(has_conflicting_normal, mis_mask, np.mean),
        "det_pos_frac_mean": safe_stat(w_diag["pos_frac"], det_mask, np.mean),
        "mis_pos_frac_mean": safe_stat(w_diag["pos_frac"], mis_mask, np.mean),
        "det_neb_rate": safe_stat(w_diag["in_neb"], det_mask, np.mean),
        "mis_neb_rate": safe_stat(w_diag["in_neb"], mis_mask, np.mean),
        "det_hit_frac_mean": safe_stat(w_diag["mean_hit_frac"], det_mask, np.mean),
        "mis_hit_frac_mean": safe_stat(w_diag["mean_hit_frac"], mis_mask, np.mean),
        "det_weight_mean": safe_stat(w_diag["mean_weight"], det_mask, np.mean),
        "mis_weight_mean": safe_stat(w_diag["mean_weight"], mis_mask, np.mean),
        "det_nom_ge_d2_mean": safe_stat(w_diag["nom_ge_d2_frac"], det_mask, np.mean),
        "mis_nom_ge_d2_mean": safe_stat(w_diag["nom_ge_d2_frac"], mis_mask, np.mean),
        "det_nom_ge_d3_mean": safe_stat(w_diag["nom_ge_d3_frac"], det_mask, np.mean),
        "mis_nom_ge_d3_mean": safe_stat(w_diag["nom_ge_d3_frac"], mis_mask, np.mean),
        "det_nom_le_d1_mean": safe_stat(w_diag["nom_le_d1_frac"], det_mask, np.mean),
        "mis_nom_le_d1_mean": safe_stat(w_diag["nom_le_d1_frac"], mis_mask, np.mean),
    }

    # Per-feature comparison when both detected and missed exist
    feature_rows: List[Dict] = []
    if np.sum(det_mask) > 0 and np.sum(mis_mask) > 0:
        X_det = data_raw[det_idx]
        X_mis = data_raw[mis_idx]
        stds_all = np.std(data_raw, axis=0)
        for j in range(m):
            fnorm = X_normal[:, j]
            fdet = X_det[:, j]
            fmis = X_mis[:, j]

            # AUC vs normal (symmetric max(auc, 1-auc))
            def sym_auc(vals_pos):
                yv = np.concatenate([np.zeros(len(fnorm)), np.ones(len(vals_pos))])
                xv = np.concatenate([fnorm, vals_pos])
                if np.unique(xv).size < 2:
                    return 0.5
                a = roc_auc_score(yv, xv)
                return float(max(a, 1.0 - a))

            try:
                _, pval = mannwhitneyu(fmis, fdet, alternative="two-sided")
            except ValueError:
                pval = 1.0

            feature_rows.append({
                "subset": sub_name,
                "metric": metric,
                "feature": j,
                "is_numerical": int(is_num[j]),
                "lambda_j": float(lam_vec[j]),
                "delta_j": float(stds_all[j] / lam_vec[j]) if is_num[j] else 0.0,
                "median_normal": float(np.median(fnorm)),
                "median_detected": float(np.median(fdet)),
                "median_missed": float(np.median(fmis)),
                "auc_det_vs_normal": sym_auc(fdet),
                "auc_mis_vs_normal": sym_auc(fmis),
                "auc_drop": sym_auc(fdet) - sym_auc(fmis),
                "cliffs_delta_mis_vs_det": cliffs_delta(fmis, fdet),
                "mannwhitney_p": float(pval),
            })

    return summary_row, feature_rows, diag_df


def write_markdown_report(df_sum: pd.DataFrame, df_feat: pd.DataFrame) -> None:
    """Write a comprehensive Persian + technical report of missed-outlier patterns."""
    lines: List[str] = []
    lines.append("# تحلیل اکتشافی تکمیلی: بررسی داده‌های پرت شناسایی‌نشده (Missed Outliers) در 3WNCROD FeatureWise")
    lines.append("")
    lines.append("این گزارش به‌عنوان مکمل پوشه `EDA/` و بر اساس خروجی‌های `result/3_FeatureWise/outliers/` تهیه شده است تا ویژگی‌های مشترک داده‌های پرت شناسایی‌نشده و علل افت عملکرد 3WNCROD روی آن‌ها مشخص شود.")
    lines.append("")

    for metric in ["AP", "ROC"]:
        sub = df_sum[df_sum["metric"] == metric].copy()
        has_missed = sub[sub["n_missed"] > 0].sort_values("miss_rate", ascending=False)
        total_out = int(sub["total_outliers"].sum())
        total_mis = int(sub["n_missed"].sum())
        total_det = int(sub["n_detected"].sum())

        lines.append(f"## ۱. نمای کلی متریک {metric}")
        lines.append(f"- کل داده‌های پرت در ۳۰ سابست: **{total_out}** | شناسایی‌شده: **{total_det}** | شناسایی‌نشده: **{total_mis}** ({total_mis / max(total_out, 1):.1%})")
        lines.append(f"- تعداد سابست‌های دارای داده پرت شناسایی‌نشده: **{len(has_missed)} از {len(sub)}**")
        lines.append("")

        if not has_missed.empty:
            lines.append(f"### سابست‌های دارای بیشترین نرخ از دست دادن پرت ({metric})")
            lines.append("| subset | score | total_outliers | detected | missed | miss_rate | mis_knn1_med | det_knn1_med | mis_camouflaged(0 IQR) | mis_hit_frac | det_hit_frac | mis_nom>=d2 | det_nom>=d2 |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for _, r in has_missed.head(15).iterrows():
                lines.append(
                    f"| {r['subset']} | {r['best_score']:.3f} | {int(r['total_outliers'])} | {int(r['n_detected'])} | {int(r['n_missed'])} | "
                    f"{r['miss_rate']:.1%} | {r['mis_knn1_median']:.2f} | {r['det_knn1_median']:.2f} | "
                    f"{r['mis_camouflaged_0iqr_rate']:.1%} | {r['mis_hit_frac_mean']:.3f} | {r['det_hit_frac_mean']:.3f} | "
                    f"{r['mis_nom_ge_d2_mean']:.3f} | {r['det_nom_ge_d2_mean']:.3f} |"
                )
            lines.append("")

            # Aggregate comparison on subsets that have both detected and missed
            both = has_missed[has_missed["n_detected"] > 0]
            if not both.empty:
                lines.append(f"### مقایسه میانگین/میانه ویژگی‌های کلیدی بین پرت‌های شناسایی‌شده و شناسایی‌نشده ({metric}، روی {len(both)} سابست)")
                metrics_pairs = [
                    ("فاصله تا نزدیک‌ترین نرمال (kNN-1)", "det_knn1_median", "mis_knn1_median"),
                    ("فاصله تا ۵ نزدیک‌ترین نرمال (kNN-5)", "det_knn5_median", "mis_knn5_median"),
                    ("فاصله از مرکز نرمال (Centroid Z)", "det_centroid_z_median", "mis_centroid_z_median"),
                    ("بیشینه Z-score تک‌ویژگی", "det_max_abs_z_median", "mis_max_abs_z_median"),
                    ("تعداد ویژگی‌های ناهنجار IQR", "det_iqr_anom_feat_median", "mis_iqr_anom_feat_median"),
                    ("نرخ پرت‌های استتارشده (۰ ویژگی IQR)", "det_camouflaged_0iqr_rate", "mis_camouflaged_0iqr_rate"),
                    ("نرخ عضویت در POS (میانگین روی ویژگی‌ها)", "det_pos_frac_mean", "mis_pos_frac_mean"),
                    ("نرخ عضویت در NEB", "det_neb_rate", "mis_neb_rate"),
                    ("نرخ تراکم محلی در X (hit/|X|)", "det_hit_frac_mean", "mis_hit_frac_mean"),
                    ("وزن میانگین 3WNCROD (1 - sqrt(hit/|X|))", "det_weight_mean", "mis_weight_mean"),
                    ("کسر همسایگان با NOM >= d2 (m/2)", "det_nom_ge_d2_mean", "mis_nom_ge_d2_mean"),
                    ("کسر همسایگان با NOM >= d3 (0.9m)", "det_nom_ge_d3_mean", "mis_nom_ge_d3_mean"),
                ]
                lines.append("| شاخص | میانگین روی Detected | میانگین روی Missed | جهت تفاوت (Missed نسبت به Detected) |")
                lines.append("| --- | --- | --- | --- |")
                for label, c_det, c_mis in metrics_pairs:
                    v_det = float(both[c_det].mean())
                    v_mis = float(both[c_mis].mean())
                    diff = v_mis - v_det
                    direction = "بیشتر" if diff > 1e-4 else ("کمتر" if diff < -1e-4 else "مشابه")
                    lines.append(f"| {label} | {v_det:.4f} | {v_mis:.4f} | {direction} ({diff:+.4f}) |")
                lines.append("")

    if not df_feat.empty:
        lines.append("## ۲. ویژگی‌هایی که بیشترین افت تفکیک‌پذیری روی پرت‌های Missed دارند")
        top_drop = (
            df_feat[df_feat["metric"] == "AP"]
            .sort_values("auc_drop", ascending=False)
            .head(20)
        )
        lines.append("| subset | feature | is_num | lambda_j | auc_det_vs_normal | auc_mis_vs_normal | auc_drop | cliffs_delta(mis vs det) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, r in top_drop.iterrows():
            lines.append(
                f"| {r['subset']} | {int(r['feature'])} | {int(r['is_numerical'])} | {r['lambda_j']:.2f} | "
                f"{r['auc_det_vs_normal']:.3f} | {r['auc_mis_vs_normal']:.3f} | {r['auc_drop']:+.3f} | {r['cliffs_delta_mis_vs_det']:+.3f} |"
            )
        lines.append("")

    lines.append("## ۳. جمع‌بندی فایل‌های تولیدشده")
    lines.append("- `EDA/missed_outliers/missed_outlier_summary.csv`: جدول ۶۰ ردیفی (۳۰ سابست × ۲ متریک) شامل تمام شاخص‌های آماری و 3WNCROD.")
    lines.append("- `EDA/missed_outliers/feature_separation_missed_vs_detected.csv`: مقایسه تک‌ویژگی بین پرت‌های شناسایی‌شده و نشده.")
    lines.append("- `EDA/missed_outliers/subsets/<subset>_<metric>_diagnostics.csv`: تشخیص کامل برای تک‌تک داده‌های پرت همراه با `dataset_row_index`.")

    (OUT_DIR / "missed_outliers_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUBSETS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_t1 = load_table1_lambdas()
    summary_rows: List[Dict] = []
    feature_rows: List[Dict] = []

    for _, row in df_t1.iterrows():
        sub_name = str(row["Subset"])
        mat_file = SUBSET_REGISTRY[sub_name]["mat_file"]
        mat_path = PROJECT_ROOT / "baseline" / "datasets" / mat_file
        m = scipy.io.loadmat(str(mat_path))["trandata"].shape[1] - 1

        for metric, lam_col, score_col in [
            ("AP", "Best_Lambda_AP", "Best_AP"),
            ("ROC", "Best_Lambda_ROC", "Best_ROC_AUC"),
        ]:
            lam_vec = parse_lambda_str(str(row[lam_col]), m)
            best_score = float(row[score_col]) if pd.notnull(row[score_col]) else float("nan")
            s_row, f_rows, _ = analyze_subset_metric(sub_name, metric, lam_vec, best_score)
            summary_rows.append(s_row)
            feature_rows.extend(f_rows)

    df_sum = pd.DataFrame(summary_rows)
    df_feat = pd.DataFrame(feature_rows)

    df_sum.to_csv(OUT_DIR / "missed_outlier_summary.csv", index=False)
    df_feat.to_csv(OUT_DIR / "feature_separation_missed_vs_detected.csv", index=False)
    write_markdown_report(df_sum, df_feat)

    print(f"Missed-outlier EDA completed. Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
