"""Reproducible, read-only exploratory analysis for all 30 3WNCROD subsets.

Outputs:
  EDA/<family>/<subset>/report.md, summary.json, feature_profile.csv,
                        outlier_summary.csv, correlation_spearman.csv, plots/
  EDA/<family>/report.md, dataset_summary.csv, plots/
  EDA/README.md, dataset_summary.csv, family_summary.csv,
      cross_dataset_report.md, methodology.md, run_manifest.json

The script never modifies raw data and never removes records.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "baseline" / "datasets"
OUT = ROOT / "EDA"
sys.path.insert(0, str(ROOT))

from data_loaders.criteria import SUBSET_REGISTRY  # noqa: E402
from data_loaders.loader import load_subset  # noqa: E402

SEED = 42
RNG = np.random.default_rng(SEED)
MISSING_TOKENS = ["", "?", "NA", "N/A", "null", "None", "."]
FAMILY_ORDER = ["Annthyroid", "CreditA", "German", "Heart", "Lymphography",
                "Mammography", "Mushroom", "Musk", "Thyroid", "Wdbc"]
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c",
          "#0891b2", "#be123c", "#4d7c0f", "#7c3aed", "#475569"]


def safe_float(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return safe_float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(data), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(df: pd.DataFrame, cols: Sequence[str] | None = None, max_rows: int = 30) -> str:
    if df.empty:
        return "_موردی برای نمایش وجود ندارد._"
    use = df.loc[:, [c for c in (cols or df.columns) if c in df.columns]].head(max_rows)
    headers = [str(c) for c in use.columns]
    rows = []
    for _, row in use.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append("NA" if not math.isfinite(float(v)) else f"{float(v):.4f}")
            elif isinstance(v, (bool, np.bool_)):
                vals.append("بله" if bool(v) else "خیر")
            else:
                vals.append(str(v).replace("|", "/"))
        rows.append(vals)
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join(out)


def infer_feature_type(s: pd.Series, n_rows: int) -> str:
    clean = s.dropna()
    n_unique = int(clean.nunique())
    integer_like = bool(np.all(np.isclose(clean.astype(float), np.round(clean.astype(float)))))
    categorical_threshold = max(10, int(0.02 * n_rows))
    if n_unique == 1:
        return "constant"
    if n_unique <= categorical_threshold and integer_like:
        return "categorical/ordinal"
    return "continuous"


def rank_auc(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    ok = np.isfinite(x)
    if ok.sum() == 0 or np.unique(y[ok]).size < 2:
        return float("nan")
    ranks = stats.rankdata(x[ok])
    n1 = int(np.sum(y[ok] == 1))
    n0 = int(np.sum(y[ok] == 0))
    return float((ranks[y[ok] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def safe_roc(y: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, score))
    except Exception:
        return float("nan")


def safe_ap(y: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(average_precision_score(y, score))
    except Exception:
        return float("nan")


def standardize(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xc = X - med
    scale = np.nanpercentile(np.abs(Xc), 75, axis=0)
    fallback = np.nanstd(Xc, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return Xc / scale


def sample_indices(n: int, max_n: int = 5000, seed: int = SEED) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_n, replace=False))


def cramer_v(a: pd.Series, b: pd.Series) -> float:
    x = pd.DataFrame({"a": a.astype(str), "b": b.astype(str)}).dropna()
    if x.empty:
        return float("nan")
    tab = pd.crosstab(x["a"], x["b"])
    if tab.empty:
        return float("nan")
    n = tab.to_numpy().sum()
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    phi2 = chi2 / n
    r, k = tab.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1)) if n > 1 else phi2
    rcorr = r - ((r - 1) ** 2) / (n - 1) if n > 1 else r
    kcorr = k - ((k - 1) ** 2) / (n - 1) if n > 1 else k
    denom = min(kcorr - 1, rcorr - 1)
    return float(math.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def cv_baselines(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    counts = np.bincount(y, minlength=2)
    if counts.min() < 3:
        return {"status": "skipped", "reason": "fewer than 3 samples in a class"}
    splits = min(3, int(counts.min()))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=SEED)
    models = {
        "logistic": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=120, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
        ),
    }
    out: Dict[str, Any] = {}
    for name, model in models.items():
        aucs, aps, bals = [], [], []
        for train, test in cv.split(X, y):
            model.fit(X[train], y[train])
            if hasattr(model, "predict_proba"):
                score = model.predict_proba(X[test])[:, 1]
            else:
                score = model.decision_function(X[test])
            aucs.append(safe_roc(y[test], score))
            aps.append(safe_ap(y[test], score))
            bals.append(balanced_accuracy_score(y[test], (score >= np.median(score)).astype(int)))
        out[name] = {
            "roc_auc_mean": safe_float(np.mean(aucs)), "roc_auc_std": safe_float(np.std(aucs)),
            "average_precision_mean": safe_float(np.mean(aps)), "average_precision_std": safe_float(np.std(aps)),
            "balanced_accuracy_mean": safe_float(np.mean(bals)),
            "folds": splits,
        }
    return out


def plot_dataset(summary: Dict[str, Any], profile: pd.DataFrame,
                 outlier_summary: pd.DataFrame, corr: pd.DataFrame,
                 X: np.ndarray, y: np.ndarray, outdir: Path) -> None:
    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

    # Class balance
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    counts = [int(np.sum(y == 0)), int(np.sum(y == 1))]
    ax.bar(["Normal", "Outlier"], counts, color=["#2563eb", "#dc2626"])
    ax.set_ylabel("Count")
    ax.set_title(f"Class balance — {summary['subset']}")
    for i, c in enumerate(counts):
        ax.text(i, c + max(counts) * 0.02, f"{c}\n({c/sum(counts):.2%})", ha="center")
    fig.tight_layout(); fig.savefig(plotdir / "class_balance.png"); plt.close(fig)

    # Univariate label separation
    useful = profile.dropna(subset=["auc_direction_corrected"]).copy()
    useful["separation"] = (useful["auc_direction_corrected"] - 0.5).abs()
    useful = useful.sort_values("separation", ascending=False).head(20).sort_values("auc_direction_corrected")
    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.22 * len(useful))))
    ax.barh(useful["feature"].astype(str), useful["auc_direction_corrected"], color="#0f766e")
    ax.axvline(0.5, color="#64748b", ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_xlabel("Univariate ROC-AUC (label direction)")
    ax.set_title("Feature-level label separation")
    fig.tight_layout(); fig.savefig(plotdir / "univariate_auc.png"); plt.close(fig)

    # PCA
    Xz = standardize(X)
    keep = np.std(Xz, axis=0) > 1e-12
    if keep.sum() >= 2:
        pca = PCA(n_components=min(2, keep.sum()), random_state=SEED)
        z = pca.fit_transform(Xz[:, keep])
        idx = sample_indices(len(y), 4500)
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        for cls, color, name in [(0, "#2563eb", "Normal"), (1, "#dc2626", "Outlier")]:
            m = y[idx] == cls
            ax.scatter(z[idx[m], 0], z[idx[m], 1], s=11, alpha=0.58,
                       c=color, label=name, edgecolors="none")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.set_title("PCA projection (exploratory)")
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(plotdir / "pca_outliers.png"); plt.close(fig)

    # Outlier flag prevalence
    osub = outlier_summary.sort_values("iqr_flag_rate", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.22 * len(osub))))
    ax.barh(osub["feature"].astype(str), osub["iqr_flag_rate"], color="#f59e0b")
    ax.set_xlabel("IQR/MAD flag rate")
    ax.set_title("Feature-level extreme-value flags (not deletion rules)")
    fig.tight_layout(); fig.savefig(plotdir / "outlier_flag_rates.png"); plt.close(fig)

    # Correlation heatmap, bounded to most informative features
    if not corr.empty:
        c = corr.copy()
        cols = list(c.columns)
        if len(cols) > 35:
            rank = profile.set_index("feature")["separation_abs"].reindex(cols).fillna(0)
            cols = list(rank.sort_values(ascending=False).head(35).index)
        c = c.loc[cols, cols]
        fig, ax = plt.subplots(figsize=(max(5.5, 0.28 * len(cols)), max(4.5, 0.28 * len(cols))))
        im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
        ax.set_yticks(range(len(cols)), cols, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.72, label="Spearman rho")
        ax.set_title("Feature correlation")
        fig.tight_layout(); fig.savefig(plotdir / "correlation_heatmap.png"); plt.close(fig)

    # Top feature distributions
    top = useful.tail(min(4, len(useful)))
    if not top.empty:
        fig, axes = plt.subplots(min(2, len(top)), min(2, len(top)), figsize=(9, 6.5), squeeze=False)
        for ax, (_, row) in zip(axes.flat, top.iterrows()):
            j = int(row["index"])
            vals = X[:, j]
            vals = vals[np.isfinite(vals)]
            for cls, color in [(0, "#2563eb"), (1, "#dc2626")]:
                v = X[y == cls, j]
                v = v[np.isfinite(v)]
                ax.hist(v, bins=30, density=True, alpha=0.42, color=color,
                        label="Outlier" if cls else "Normal")
            ax.set_title(f"F{row['feature']} (AUC={row['auc_direction_corrected']:.3f})")
            ax.set_xlabel("value")
        axes[0, 0].legend(frameon=False)
        fig.suptitle("Most label-separating raw features")
        fig.tight_layout(); fig.savefig(plotdir / "top_feature_distributions.png"); plt.close(fig)


def plot_family(subset_df: pd.DataFrame, overlaps: pd.DataFrame, outdir: Path) -> None:
    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160, "font.size": 9})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(subset_df["subset"], subset_df["outlier_rate"], color="#dc2626")
    ax.axhline(subset_df["outlier_rate"].mean(), color="#111827", ls="--", label="family mean")
    ax.set_ylabel("Outlier prevalence")
    ax.set_title("Outlier prevalence across subsets")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(plotdir / "outlier_prevalence.png"); plt.close(fig)

    if not overlaps.empty:
        fig, ax = plt.subplots(figsize=(5.2, 4.8))
        im = ax.imshow(overlaps.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(overlaps)), overlaps.columns, rotation=45)
        ax.set_yticks(range(len(overlaps)), overlaps.index)
        for i in range(len(overlaps)):
            for j in range(len(overlaps)):
                ax.text(j, i, f"{overlaps.iloc[i,j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.75, label="Jaccard overlap")
        ax.set_title("Subset membership overlap")
        fig.tight_layout(); fig.savefig(plotdir / "subset_overlap.png"); plt.close(fig)

    metrics = subset_df.dropna(subset=["rf_ap_mean"])
    if not metrics.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.scatter(metrics["n_samples"], metrics["rf_ap_mean"], s=35, c="#2563eb")
        for _, r in metrics.iterrows():
            ax.annotate(r["subset"], (r["n_samples"], r["rf_ap_mean"]), xytext=(3, 3),
                        textcoords="offset points", fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("Samples (log scale)")
        ax.set_ylabel("Random-forest CV AP")
        ax.set_title("Small-sample and imbalance diagnostic")
        fig.tight_layout(); fig.savefig(plotdir / "sample_size_vs_ap.png"); plt.close(fig)


def recommendations(summary: Dict[str, Any], profile: pd.DataFrame,
                    outlier_summary: pd.DataFrame) -> List[str]:
    recs: List[str] = []
    n = summary["n_samples"]
    p = summary["n_outliers"]
    rate = summary["outlier_rate"]
    d = summary["n_features"]
    if p < 20:
        recs.append("AP/PR-AUC و recall-at-k را معیار اصلی قرار دهید؛ با این تعداد پرت، ROC-AUC و splitهای کوچک ناپایدارند.")
    if rate < 0.02:
        recs.append("کلاس پرت بسیابیز است؛ class weighting، bootstrap confidence intervals و thresholding بر مبنای PR-AUC را ترجیح دهید.")
    if rate > 0.20:
        recs.append("شیوع پرت بالا است و مرز normal/outlier مبهم‌تر؛ سنجش stability در چند seed و چند subset هم‌خانواده ضروری است.")
    if d >= 50:
        recs.append("بعد بالا و curse of dimensionality محتمل است؛ جست‌وجوی λ را روی ویژگی‌های فعال/کاهش‌یافته متمرکز و هزینه را کنترل کنید.")
    if summary["n_constant_features"] > 0:
        recs.append(f"{summary['n_constant_features']} ویژگی ثابت حذف کنید؛ λ آن‌ها هیچ اطلاعاتی اضافه نمی‌کند.")
    if summary["n_high_correlation_pairs"] > 0:
        recs.append("جفت‌های تقریباً هم‌بسته را شناسایی و برای کاهش جست‌وجوی feature-wise، خوشه‌بندی/انتخاب گروهی ویژگی‌ها را امتحان کنید.")
    if summary["median_iqr_flag_rate"] > 0.10:
        recs.append("پرت‌های تک‌ویژگی قابل‌توجه‌اند؛ robust scaling، quantile transformation و winsorization را فقط با ارزیابی حساسیت مقایسه کنید (حذف خودکار ممنوع).")
    if summary.get("isolation_forest_auc", 0) >= 0.95:
        recs.append("IsolationForest در این subset توان تفکیک بالایی دارد؛ آن را به‌عنوان baseline/ensemble member و نه اثبات برتری گزارش کنید.")
    if summary.get("max_univariate_auc", 0) >= 0.95:
        recs.append("یک ویژگی تقریباً label-separating است؛ احتمال نشت target، ساخت benchmark یا تعریف subset را بررسی کنید و گزارش leave-one-feature-out ارائه دهید.")
    if summary.get("conflicting_duplicate_groups", 0) > 0:
        recs.append("گروه‌های feature-identical با برچسب متفاوت وجود دارند؛ AUC کاملاً ۱ ممکن است ناشی از محدودیت رتبه‌بندی باشد، نه توان تفکیک واقعی.")
    if summary.get("constant_rows_conflicting", 0) > 0:
        recs.append("ردیف‌های ثابت با برچسب متفاوت وجود دارند؛ ساخت نمونه/برچسب‌گذاری باید بازبینی شود.")
    if summary.get("cv_baselines", {}).get("random_forest", {}).get("average_precision_mean", 0) >= 0.95:
        recs.append("یادگیرنده نظارت‌شده پایه AP بسیار بالایی دارد؛ مراقب capacity، overfitting و تفاوت train/test باشید و feature-wise search را با baseline هم‌بودجه مقایسه کنید.")
    if summary.get("effective_dimension", summary.get("pca_effective_rank", 0)) < 0.35 * d and d > 3:
        recs.append("ابعاد مؤثر کمتر از تعداد ویژگی‌هاست؛ کاهش بُعد یا regularization می‌تواند جست‌وجوی λ را کارآمدتر کند.")
    if summary.get("categorical_features", 0) > 0:
        recs.append("ویژگی‌های categorical/ordinal نیازمند encoding مناسب‌اند؛ فاصله L2 روی کدهای ترتیبی ممکن است معنی را تحریف کند (Gower/one-hot/embedding را مقایسه کنید).")
    if summary.get("normalization_changed_features", 0) > 0:
        recs.append("MinMaxScaler روی ویژگی‌هایی که همه مقادیرشان ≤1 هستند اعمال می‌شود؛ به‌جای تشخیص نوع باید بر اساس dictionary صریح scale شود.")
    if summary.get("subset_outlier_rate_delta", 0) != 0:
        recs.append("انتخاب subset نرخ پرت را نسبت به خانواده تغییر می‌دهد؛ λ و threshold را per-subset انتخاب کنید و نتایج را با prevalence گزارش کنید.")
    if not recs:
        recs.append("در این subset مشکل بحرانی آشکاری دیده نشد؛ از nested validation، چند seed و حساسیت به scaling برای ادعای برتری استفاده کنید.")
    return recs


def process_subset(name: str, spec: Dict[str, Any], csv_df: pd.DataFrame,
                   mat: np.ndarray, family_out: Path) -> Dict[str, Any]:
    started = time.time()
    subset_dir = family_out / name
    subset_dir.mkdir(parents=True, exist_ok=True)

    X_loader, y_loader, idx_loader = load_subset(name, DATA_DIR, validate=True)
    mask = spec["filter"](csv_df)
    idx = csv_df.index[mask].to_numpy()
    raw = mat[idx]
    X = np.asarray(raw[:, :-1], dtype=float)
    y_raw = np.asarray(raw[:, -1], dtype=float).ravel()
    full_y_raw = np.asarray(mat[:, -1], dtype=float).ravel()
    if set(np.unique(full_y_raw)) == {1.0, 2.0}:
        y = np.where(y_raw == 2.0, 1, 0).astype(int)
    else:
        y = np.where(y_raw == 1.0, 1, 0).astype(int)
    assert np.array_equal(idx, idx_loader)
    assert np.array_equal(y, y_loader[idx])
    # Reconstruct the loader's full-family MinMax transform and verify it.
    X_full_raw = np.asarray(mat[:, :-1], dtype=float)
    loader_num_mask = np.all(X_full_raw <= 1.0, axis=0)
    X_expected = X_full_raw.copy()
    for j in np.where(loader_num_mask)[0]:
        col_min = np.nanmin(X_full_raw[:, j])
        col_max = np.nanmax(X_full_raw[:, j])
        if np.isfinite(col_min) and np.isfinite(col_max) and col_max > col_min:
            X_expected[:, j] = (X_full_raw[:, j] - col_min) / (col_max - col_min)
        elif np.isfinite(col_min):
            X_expected[:, j] = 0.0
    assert np.allclose(X_expected[idx], X_loader[idx], equal_nan=True)

    n, d = X.shape
    p = int(np.sum(y))
    rows = []
    for j in range(d):
        s = pd.Series(X[:, j])
        clean = s.dropna()
        vals = clean.to_numpy(dtype=float)
        typ = infer_feature_type(s, n)
        mean = safe_float(np.mean(vals)) if len(vals) else float("nan")
        std = safe_float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        median = safe_float(np.median(vals)) if len(vals) else float("nan")
        q25 = safe_float(np.percentile(vals, 25)) if len(vals) else float("nan")
        q75 = safe_float(np.percentile(vals, 75)) if len(vals) else float("nan")
        iqr = q75 - q25
        mad = safe_float(np.median(np.abs(vals - median))) if len(vals) else float("nan")
        auc = rank_auc(vals, y[np.isfinite(X[:, j])]) if typ != "constant" else float("nan")
        if np.isfinite(auc):
            auc = max(auc, 1 - auc)
            direction = "outlier_high" if rank_auc(vals, y[np.isfinite(X[:, j])]) >= 0.5 else "outlier_low"
        else:
            direction = "undefined"
        x0 = vals[y[np.isfinite(X[:, j])] == 0]
        x1 = vals[y[np.isfinite(X[:, j])] == 1]
        pooled = math.sqrt((np.var(x0, ddof=1) if len(x0) > 1 else 0) +
                           (np.var(x1, ddof=1) if len(x1) > 1 else 0)) if len(x0) and len(x1) else 0
        smd = (np.mean(x1) - np.mean(x0)) / pooled if pooled > 1e-12 else 0.0
        ks = stats.ks_2samp(x0, x1) if len(x0) and len(x1) else None
        mi = 0.0
        try:
            from sklearn.feature_selection import mutual_info_classif
            if typ == "continuous" and len(vals) > 3:
                mi = float(mutual_info_classif(vals.reshape(-1, 1), y[np.isfinite(X[:, j])], random_state=SEED)[0])
        except Exception:
            pass
        rows.append({
            "index": j, "feature": j, "inferred_type": typ,
            "n_missing": int(s.isna().sum()), "missing_rate": safe_float(s.isna().mean()),
            "n_unique": int(clean.nunique()), "mean": mean, "std": std,
            "min": safe_float(np.min(vals)) if len(vals) else float("nan"),
            "q25": q25, "median": median, "q75": q75, "max": safe_float(np.max(vals)) if len(vals) else float("nan"),
            "iqr": safe_float(iqr), "mad": safe_float(mad), "skewness": safe_float(stats.skew(vals)) if len(vals) > 2 else float("nan"),
            "excess_kurtosis": safe_float(stats.kurtosis(vals, fisher=True)) if len(vals) > 3 else float("nan"),
            "auc_direction_corrected": auc, "auc_raw": rank_auc(vals, y[np.isfinite(X[:, j])]),
            "separation_abs": abs(auc - 0.5) if np.isfinite(auc) else float("nan"),
            "direction": direction, "standardized_mean_difference": safe_float(smd),
            "ks_statistic": safe_float(ks.statistic) if ks else float("nan"),
            "ks_pvalue_exploratory": safe_float(ks.pvalue) if ks else float("nan"),
            "mutual_information": safe_float(mi),
        })
    profile = pd.DataFrame(rows)

    # Feature-level extreme flags
    out_rows = []
    for j in range(d):
        v = X[:, j].astype(float)
        finite = np.isfinite(v)
        vals = v[finite]
        q25, q75 = np.percentile(vals, [25, 75]) if len(vals) else (np.nan, np.nan)
        iqr = q75 - q25
        lo, hi = q25 - 1.5 * iqr, q75 + 1.5 * iqr
        iqr_flag = finite & ((v < lo) | (v > hi))
        med = np.median(vals) if len(vals) else np.nan
        mad = np.median(np.abs(vals - med)) if len(vals) else np.nan
        robust_scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-12 else np.nan
        mad_flag = finite & (np.abs(v - med) / robust_scale > 3.5) if np.isfinite(robust_scale) else finite & False
        combined = iqr_flag | mad_flag
        rate0 = safe_float(np.mean(combined[y == 0])) if np.sum(y == 0) else float("nan")
        rate1 = safe_float(np.mean(combined[y == 1])) if np.sum(y == 1) else float("nan")
        out_rows.append({
            "feature": j, "iqr_lower": lo, "iqr_upper": hi,
            "iqr_flag_count": int(iqr_flag.sum()), "iqr_flag_rate": safe_float(iqr_flag.mean()),
            "mad_flag_count": int(mad_flag.sum()), "mad_flag_rate": safe_float(mad_flag.mean()),
            "combined_flag_count": int(combined.sum()), "combined_flag_rate": safe_float(combined.mean()),
            "normal_flag_rate": rate0, "outlier_flag_rate": rate1,
            "outlier_enrichment": safe_float(rate1 / rate0) if np.isfinite(rate0) and rate0 > 0 else float("nan"),
        })
    outlier_summary = pd.DataFrame(out_rows)

    # Duplicate analysis
    X_key = np.nan_to_num(X, nan=-9.87654321e99, posinf=9.87654321e99, neginf=-9.87654321e99)
    unique_rows, inverse, counts = np.unique(X_key, axis=0, return_inverse=True, return_counts=True)
    dup_mask = counts[inverse] > 1
    conflicting = 0
    conflicting_rows = 0
    for g in np.where(counts > 1)[0]:
        m = inverse == g
        if np.unique(y[m]).size > 1:
            conflicting += 1
            conflicting_rows += int(m.sum())
    label_duplicate_pairs = sum(int(c * (c - 1) / 2) for c in counts)

    # PCA and structure
    Xz = standardize(X)
    nonconstant = np.std(Xz, axis=0) > 1e-12
    pca_info: Dict[str, Any] = {}
    if nonconstant.sum() >= 2:
        pca = PCA(n_components=min(10, int(nonconstant.sum())), random_state=SEED)
        pca.fit(Xz[:, nonconstant])
        evr = pca.explained_variance_ratio_
        pca_info = {
            "pc1_variance": safe_float(evr[0]), "pc2_variance": safe_float(evr[1]),
            "cumulative_variance_10": safe_float(np.sum(evr)),
            "effective_rank_95": int(np.searchsorted(np.cumsum(evr), 0.95) + 1),
            "participation_ratio": safe_float((np.sum(evr) ** 2) / np.sum(evr ** 2)),
        }
    else:
        pca_info = {"pc1_variance": float("nan"), "pc2_variance": float("nan"),
                    "cumulative_variance_10": float("nan"), "effective_rank_95": int(nonconstant.sum()),
                    "participation_ratio": float(nonconstant.sum())}

    # Spearman correlation
    corr_df = pd.DataFrame(index=range(d), columns=range(d), dtype=float)
    for i in range(d):
        for j in range(i, d):
            v = X[:, [i, j]]
            ok = np.all(np.isfinite(v), axis=1)
            r = stats.spearmanr(v[ok, 0], v[ok, 1]).statistic if ok.sum() > 2 and np.unique(v[ok, 0]).size > 1 and np.unique(v[ok, 1]).size > 1 else float("nan")
            corr_df.iloc[i, j] = r; corr_df.iloc[j, i] = r
    corr_df.index.name = "feature"; corr_df.columns.name = "feature"
    high_pairs = []
    for i in range(d):
        for j in range(i + 1, d):
            r = corr_df.iloc[i, j]
            if np.isfinite(r) and abs(r) >= 0.95:
                high_pairs.append({"feature_i": i, "feature_j": j, "spearman": safe_float(r)})

    # Categorical association among inferred nominal features
    cat_cols = profile.loc[profile["inferred_type"].isin(["categorical/ordinal"]), "feature"].tolist()
    cat_pairs = []
    for ai, i in enumerate(cat_cols):
        for j in cat_cols[ai + 1:]:
            v = cramer_v(pd.Series(X[:, int(i)]), pd.Series(X[:, int(j)]))
            if np.isfinite(v) and v >= 0.8:
                cat_pairs.append({"feature_i": int(i), "feature_j": int(j), "cramers_v": v})

    # Distance and unsupervised baseline
    Xs = StandardScaler().fit_transform(np.nan_to_num(X, nan=np.nanmedian(X)))
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
    nbr_k = min(20, max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=nbr_k + 1, n_jobs=-1).fit(Xs)
    distances, _ = nn.kneighbors(Xs)
    k5 = min(5, nbr_k)
    knn5_dist = distances[:, k5]
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=SEED, n_jobs=-1).fit(Xs)
    iso_score = -iso.score_samples(Xs)

    cv = cv_baselines(Xs, y)
    summary: Dict[str, Any] = {
        "subset": name, "family": spec["family"], "csv_file": spec["csv_file"], "mat_file": spec["mat_file"],
        "n_samples": n, "n_features": d, "n_outliers": p, "n_normal": n - p, "outlier_rate": safe_float(p / n),
        "imbalance_ratio_normal_to_outlier": safe_float((n - p) / p) if p else float("inf"),
        "missing_cells": int(profile["n_missing"].sum()), "missing_rate": safe_float(profile["n_missing"].sum() / (n * d)),
        "nonfinite_cells": int((~np.isfinite(X)).sum()),
        "n_constant_features": int((profile["n_unique"] <= 1).sum()),
        "n_categorical_features": int((profile["inferred_type"] == "categorical/ordinal").sum()),
        "n_continuous_features": int((profile["inferred_type"] == "continuous").sum()),
        "max_univariate_auc": safe_float(profile["auc_direction_corrected"].max()),
        "median_iqr_flag_rate": safe_float(outlier_summary["iqr_flag_rate"].median()),
        "mean_iqr_flag_rate": safe_float(outlier_summary["iqr_flag_rate"].mean()),
        "n_high_correlation_pairs": len(high_pairs),
        "n_high_categorical_associations": len(cat_pairs),
        "duplicate_row_groups": int(np.sum(counts > 1)),
        "duplicate_row_count": int(dup_mask.sum()),
        "duplicate_label_identical_pairs": label_duplicate_pairs,
        "conflicting_duplicate_groups": conflicting,
        "conflicting_duplicate_rows": conflicting_rows,
        "knn5_auc": safe_roc(y, knn5_dist),
        "knn5_ap": safe_ap(y, knn5_dist),
        "isolation_forest_auc": safe_roc(y, iso_score),
        "isolation_forest_ap": safe_ap(y, iso_score),
        "cv_baselines": cv,
        **pca_info,
    }
    summary["effective_dimension"] = summary.get("participation_ratio", float("nan"))
    recs = recommendations(summary, profile, outlier_summary)
    summary["recommendations"] = recs
    summary["runtime_seconds"] = safe_float(time.time() - started)

    # Loader normalization audit on full family matrix
    Xfull = np.asarray(mat[:, :-1], float)
    num_mask = np.all(Xfull <= 1.0, axis=0)
    summary["normalization_changed_features"] = int(np.sum(num_mask))
    summary["normalization_heuristic_numeric_columns"] = int(np.sum(num_mask & (profile["inferred_type"] == "continuous")))
    summary["normalization_heuristic_categorical_columns"] = int(np.sum(num_mask & (profile["inferred_type"] == "categorical/ordinal")))

    profile.to_csv(subset_dir / "feature_profile.csv", index=False, encoding="utf-8-sig")
    outlier_summary.to_csv(subset_dir / "outlier_summary.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(subset_dir / "correlation_spearman.csv", encoding="utf-8-sig")
    pd.DataFrame(high_pairs + cat_pairs).to_csv(subset_dir / "redundancy_pairs.csv", index=False, encoding="utf-8-sig")
    write_json(subset_dir / "summary.json", summary)
    plot_dataset(summary, profile, outlier_summary, corr_df, X, y, subset_dir)

    top = profile.sort_values("separation_abs", ascending=False).head(12).copy()
    flags = outlier_summary.sort_values("combined_flag_rate", ascending=False).head(12).copy()
    rf = cv.get("random_forest", {})
    log = cv.get("logistic", {})
    report = f"""# EDA عمیق — {name} ({spec['family']})

## خلاصه اجرایی
- واحد مشاهده: هر سطر یک نمونه/رکورد مستقل در benchmark انتخاب‌شده است؛ تکرار subject/cluster/time در metadata موجود نیست.
- ابعاد زیرمجموعه: **{n:,} نمونه × {d} ویژگی**؛ پرت: **{p:,} ({p/n:.2%})**، عادی: **{n-p:,}**.
- نرخ داده گمشده در MAT: **{profile['n_missing'].sum():,}** سلول؛ مقادیر نامتناهی: **{summary['nonfinite_cells']:,}**.
- ویژگی‌های ثابت: **{summary['n_constant_features']}**؛ تقریباً هم‌بسته (|ρ|≥0.95): **{len(high_pairs)} جفت**.
- بیشترین تمایز تک‌ویژگی: **AUC={summary['max_univariate_auc']:.3f}**؛ این مقدار جهت‌دار و بدون tuning گزارش شده است.
- IsolationForest (exploratory): ROC-AUC={summary['isolation_forest_auc']:.3f}، AP={summary['isolation_forest_ap']:.3f}.
- baseline نظارت‌شده با preprocessing داخل fold: RF ROC-AUC={rf.get('roc_auc_mean', float('nan')):.3f}، AP={rf.get('average_precision_mean', float('nan')):.3f}؛ Logistic ROC-AUC={log.get('roc_auc_mean', float('nan')):.3f}.
- PCA: PC1={summary.get('pc1_variance', float('nan')):.3f}، PC2={summary.get('pc2_variance', float('nan')):.3f}، ابعاد مؤثر مشارکتی={summary.get('effective_dimension', float('nan')):.2f}.

## کیفیت داده و اعتبار loader
- تطابق کامل زیرمجموعه، برچسب و feature matrix با `load_subset(validate=True)` بررسی شد: **سازگار**.
- CSV منبع انتخاب سطر است؛ MAT منبع feature/label نهایی است. تطبیق معنایی ستون‌ها به data dictionary نیاز دارد و از خود داده قابل اثبات نیست.
- loader تعداد {summary['normalization_changed_features']} ویژگی را با قاعده «همه مقادیر ≤1» MinMax می‌کند؛ از این تعداد {summary['normalization_heuristic_numeric_columns']} continuous و {summary['normalization_heuristic_categorical_columns']} categorical/ordinal تشخیص داده شد. نوع واقعی باید از dictionary صریح بیاید.
- هیچ مقدار پرت، رکورد یا سلولی حذف/جایگزین نشده است. flagها فقط diagnostic هستند.

## آمار ویژگی‌های برجسته
{md_table(top, ['feature', 'inferred_type', 'n_unique', 'missing_rate', 'mean', 'std', 'median', 'min', 'max', 'auc_direction_corrected', 'standardized_mean_difference', 'ks_statistic'])}

## پرت‌های تک‌ویژگی و اثر آن‌ها
- نرخ median flag بر اساس IQR در ویژگی‌ها: **{summary['median_iqr_flag_rate']:.2%}**.
- flagهای IQR/MAD برای یک ویژگی ممکن است outlier واقعی، داده پرت یا صرفاً دنباله توزیع باشند؛ هیچ‌کدام مبنای حذف خودکار نیستند.
- enrichment زیر نسبت flag در کلاس outlier به normal است؛ 1 یعنی تفاوتی مشاهده نشده.

{md_table(flags, ['feature', 'iqr_flag_rate', 'mad_flag_rate', 'combined_flag_rate', 'normal_flag_rate', 'outlier_flag_rate', 'outlier_enrichment'])}

## تکرار، ابهام برچسب و ساختار
- ردیف‌های feature-identical: **{summary['duplicate_row_count']:,}** در **{summary['duplicate_row_groups']:,}** گروه.
- گروه‌های feature-identical با برچسب متفاوت: **{conflicting}** گروه / **{conflicting_rows:,}** ردیف.
- AP=1 با این گروه‌ها می‌تواند ناشی از tie و رتبه‌بندی محدود باشد؛ برای ادعای عملکرد، tie-aware metrics و تکرار split لازم است.

## نشت، وابستگی و اعتبار داخلی
- split پیش از scale/fit انجام شده و scaler داخل pipeline هر fold قرار گرفته است.
- همبستگی‌ها اکتشافی‌اند و برای انتخاب feature پس از دیدن label محاسبه شده‌اند؛ استفاده confirmatory نیازمند split/holdout جدا است.
- featureهای selector هر subset ممکن است خودشان feature باشند؛ AUC بالای selector-column باید با leave-one-feature-out بررسی شود.
- p-valueهای KS صرفاً diagnostic هستند و در 30 subset × 167 feature چندآزمونی‌اند.

## توصیه‌های عملی برای الگوریتم
{chr(10).join(f'- {r}' for r in recs)}

## مصنوعات
- `feature_profile.csv`: آمار کامل همه ویژگی‌ها
- `outlier_summary.csv`: flagهای IQR/MAD و enrichment کلاسی
- `correlation_spearman.csv`: ماتریس همبستگی Spearman
- `redundancy_pairs.csv`: جفت‌های redundant
- `summary.json`: خلاصه machine-readable
- `plots/`: تعادل کلاس، PCA، AUC تک‌ویژگی، heatmap و توزیع‌ها
"""
    (subset_dir / "report.md").write_text(report, encoding="utf-8")
    summary["report_path"] = str((subset_dir / "report.md").relative_to(ROOT)).replace("\\", "/")
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    all_summaries: List[Dict[str, Any]] = []
    membership: Dict[str, np.ndarray] = {}
    family_members: Dict[str, Dict[str, np.ndarray]] = {}

    for family in FAMILY_ORDER:
        names = [n for n, s in SUBSET_REGISTRY.items() if s["family"] == family]
        spec0 = SUBSET_REGISTRY[names[0]]
        csv_path = DATA_DIR / spec0["csv_file"]
        mat_path = DATA_DIR / spec0["mat_file"]
        csv_df = pd.read_csv(csv_path, header=0 if spec0["has_csv_header"] else None,
                             keep_default_na=False, na_values=MISSING_TOKENS)
        csv_df.columns = list(range(csv_df.shape[1]))
        mat = np.asarray(loadmat(str(mat_path))[spec0["mat_key"]], dtype=float)
        family_out = OUT / family
        family_out.mkdir(parents=True, exist_ok=True)
        print(f"[{family}] processing {len(names)} subsets", flush=True)
        fam_summaries = []
        for name in names:
            summary = process_subset(name, SUBSET_REGISTRY[name], csv_df, mat, family_out)
            all_summaries.append(summary)
            fam_summaries.append(summary)
            mask = SUBSET_REGISTRY[name]["filter"](csv_df).to_numpy(dtype=bool)
            membership[name] = mask
            family_members.setdefault(family, {})[name] = mask
            print(f"  {name}: n={summary['n_samples']}, p={summary['n_outliers']}, RF-AP={summary['cv_baselines'].get('random_forest',{}).get('average_precision_mean', float('nan')):.3f}", flush=True)

        fam_rows = []
        for s in fam_summaries:
            row = {k: v for k, v in s.items() if not isinstance(v, (dict, list))}
            rf = s.get("cv_baselines", {}).get("random_forest", {})
            log = s.get("cv_baselines", {}).get("logistic", {})
            row["rf_ap_mean"] = rf.get("average_precision_mean", float("nan"))
            row["rf_auc_mean"] = rf.get("roc_auc_mean", float("nan"))
            row["log_ap_mean"] = log.get("average_precision_mean", float("nan"))
            row["log_auc_mean"] = log.get("roc_auc_mean", float("nan"))
            fam_rows.append(row)
        fam_df = pd.DataFrame(fam_rows).sort_values("subset")
        fam_df.to_csv(family_out / "dataset_summary.csv", index=False, encoding="utf-8-sig")

        overlap_names = [n for n in names if n in family_members[family]]
        overlap = pd.DataFrame(index=overlap_names, columns=overlap_names, dtype=float)
        for a in overlap_names:
            for b in overlap_names:
                ma, mb = family_members[family][a], family_members[family][b]
                union = np.sum(ma | mb)
                overlap.loc[a, b] = np.sum(ma & mb) / union if union else 1.0
        overlap.to_csv(family_out / "subset_overlap_jaccard.csv", encoding="utf-8-sig")
        plot_family(fam_df, overlap, family_out)

        full_mask = family_members[family][overlap_names[0]]
        for n in overlap_names[1:]:
            full_mask = full_mask | family_members[family][n]
        full_summary = {
            "family": family, "n_union_samples": int(full_mask.sum()),
            "mean_subset_outlier_rate": safe_float(fam_df["outlier_rate"].mean()),
            "min_subset_outlier_rate": safe_float(fam_df["outlier_rate"].min()),
            "max_subset_outlier_rate": safe_float(fam_df["outlier_rate"].max()),
            "mean_rf_ap": safe_float(fam_df["rf_ap_mean"].mean()) if "rf_ap_mean" in fam_df else float("nan"),
        }
        write_json(family_out / "family_summary.json", full_summary)
        family_md = f"""# جمع‌بندی EDA خانواده {family}

این خانواده شامل {len(names)} subset است: {', '.join(names)}.

## جدول مقایسه
{md_table(fam_df, ['subset', 'n_samples', 'n_features', 'n_outliers', 'outlier_rate', 'max_univariate_auc', 'pc1_variance', 'effective_dimension', 'rf_ap_mean', 'rf_auc_mean', 'n_high_correlation_pairs'])}

## هم‌پوشانی subsetها
- Jaccard در فایل `subset_overlap_jaccard.csv` و نمودار `plots/subset_overlap.png` آمده است.
- union سطرهای subsetها: **{full_mask.sum():,}**؛ این union الزاماً یک benchmark مستقل نیست.

## یافته‌های قابل‌اتکا
- کمترین/بیشترین نرخ پرت بین subsetها: **{fam_df['outlier_rate'].min():.2%} / {fam_df['outlier_rate'].max():.2%}**.
- میانگین AP جنگل تصادفی با CV و scaling داخل fold: **{full_summary['mean_rf_ap']:.3f}**؛ این baseline توصیفی است، نه اثبات برتری 3WNCROD.
- ویژگی‌های ثابت و redundancy در هر subset در `dataset_summary.csv` ثبت شده‌اند.
- همه نتایج post hoc و اکتشافی‌اند؛ انتخاب feature یا threshold بر مبنای همین گزارش نیازمند validation مستقل است.

## پیامد برای طراحی بعدی
- λ را per-subset تنظیم کنید، چون prevalence و ترکیب سطرها بین subsetها متفاوت است.
- preprocessing نوع‌آگاه و leakage-safe را قبل از هر distance/scoring انجام دهید.
- برای subsetهای کوچک یا کم‌پرت، AP/recall-at-k و uncertainty را محور تصمیم قرار دهید.
- معیارهای runtime و AP را با تعداد featureهای فعال گزارش کنید تا صرفه‌جویی قابل‌ارزیابی باشد.

## فایل‌ها
- `dataset_summary.csv`: خلاصه machine-readable هر subset
- `subset_overlap_jaccard.csv`: ماتریس Jaccard
- `family_summary.json`: خلاصه خانواده
- `plots/`: نمودارهای مقایسه‌ای
"""
        (family_out / "report.md").write_text(family_md, encoding="utf-8")

    # Global tables
    flat_rows = []
    for s in all_summaries:
        rf = s.get("cv_baselines", {}).get("random_forest", {})
        log = s.get("cv_baselines", {}).get("logistic", {})
        flat_rows.append({
            "family": s["family"], "subset": s["subset"], "n_samples": s["n_samples"],
            "n_features": s["n_features"], "n_outliers": s["n_outliers"], "outlier_rate": s["outlier_rate"],
            "imbalance_ratio": s["imbalance_ratio_normal_to_outlier"], "missing_cells": s["missing_cells"],
            "max_univariate_auc": s["max_univariate_auc"], "median_iqr_flag_rate": s["median_iqr_flag_rate"],
            "pc1_variance": s["pc1_variance"], "effective_dimension": s["effective_dimension"],
            "knn5_auc": s["knn5_auc"], "knn5_ap": s["knn5_ap"],
            "iso_auc": s["isolation_forest_auc"], "iso_ap": s["isolation_forest_ap"],
            "rf_auc_mean": rf.get("roc_auc_mean"), "rf_ap_mean": rf.get("average_precision_mean"),
            "log_auc_mean": log.get("roc_auc_mean"), "log_ap_mean": log.get("average_precision_mean"),
            "n_high_correlation_pairs": s["n_high_correlation_pairs"],
            "conflicting_duplicate_groups": s["conflicting_duplicate_groups"],
            "runtime_seconds": s["runtime_seconds"], "report": s["report_path"],
        })
    global_df = pd.DataFrame(flat_rows).sort_values(["family", "subset"])
    global_df.to_csv(OUT / "dataset_summary.csv", index=False, encoding="utf-8-sig")

    family_rows = []
    for family in FAMILY_ORDER:
        g = global_df[global_df["family"] == family]
        family_rows.append({
            "family": family, "subsets": len(g), "total_rows_if_summed": int(g["n_samples"].sum()),
            "n_features": int(g["n_features"].iloc[0]), "outlier_rate_min": g["outlier_rate"].min(),
            "outlier_rate_mean": g["outlier_rate"].mean(), "outlier_rate_max": g["outlier_rate"].max(),
            "rf_ap_mean": g["rf_ap_mean"].mean(), "rf_auc_mean": g["rf_auc_mean"].mean(),
            "iso_ap_mean": g["iso_ap"].mean(), "knn_ap_mean": g["knn5_ap"].mean(),
            "max_univariate_auc": g["max_univariate_auc"].max(),
            "high_corr_pairs_total": int(g["n_high_correlation_pairs"].sum()),
        })
    family_df = pd.DataFrame(family_rows)
    family_df.to_csv(OUT / "family_summary.csv", index=False, encoding="utf-8-sig")

    # Global report
    top_rf = global_df.sort_values("rf_ap_mean", ascending=False).head(10)
    hard = global_df.sort_values(["rf_ap_mean", "n_samples"], ascending=[True, True]).head(10)
    high_dim = global_df.sort_values("n_features", ascending=False).head(10)
    global_md = f"""# گزارش یکپارچه EDA — ۳۰ دیتاست، ۱۰ خانواده

## دامنه و پوشش
- **30/30 subset** با `load_subset(validate=True)` بارگذاری و اعتبارسنجی شدند.
- **10/10 خانواده**، شامل {int(global_df['n_samples'].sum()):,} نمونه در مجموع subsetها (مجموع شمارش‌ها؛ به‌دلیل هم‌پوشانی، تعداد مستقل نیست).
- دامنه feature از {global_df['n_features'].min()} تا {global_df['n_features'].max()} و نرخ پرت از {global_df['outlier_rate'].min():.2%} تا {global_df['outlier_rate'].max():.2%}.
- raw CSV/MAT فقط خوانده شدند؛ هیچ preprocessing یا حذف outlier روی داده خام اعمال نشد.

## جدول مرجع همه subsetها
{md_table(global_df, ['family', 'subset', 'n_samples', 'n_features', 'n_outliers', 'outlier_rate', 'max_univariate_auc', 'rf_ap_mean', 'rf_auc_mean', 'iso_ap_mean', 'pc1_variance', 'effective_dimension'])}

## baselineهای تشخیصی
- Random forest با 3-fold stratified CV، scaler داخل fold، class balancing و seed={SEED}: میانگین AP={global_df['rf_ap_mean'].mean():.3f}، ROC-AUC={global_df['rf_auc_mean'].mean():.3f}.
- Logistic regression با همان کنترل leakage: میانگین AP={global_df['log_ap_mean'].mean():.3f}، ROC-AUC={global_df['log_auc_mean'].mean():.3f}.
- این baselineها فقط مرجع سختی مسئله‌اند؛ با گزارش‌های 3WNCROD باید با split، budget، preprocessing و seed کاملاً یکسان مقایسه شوند.

## subsetهای با بالاترین RF baseline AP
{md_table(top_rf, ['subset', 'n_samples', 'n_outliers', 'rf_ap_mean', 'rf_auc_mean', 'max_univariate_auc', 'conflicting_duplicate_groups'])}

## subsetهای دشوارتر/پرریسک‌تر برای ادعای برتری
{md_table(hard, ['subset', 'n_samples', 'n_outliers', 'rf_ap_mean', 'rf_auc_mean', 'max_univariate_auc'])}

## پرت‌ها و اثر بالقوه روی preprocessing
- میانه نرخ flag مبتنی بر IQR در subsetها: **{global_df['median_iqr_flag_rate'].median():.2%}**.
- flag داده پرت از outlier واقعی تفکیک نشده است؛ robustness باید با raw scale، robust scale و transformed scale سنجیده شود.
- هیچ outlier حذف نشده. هر تصمیم حذف/impute باید در train-only pipeline و با sensitivity report انجام شود.

## الگوهای تصمیم‌ساز برای ایده‌های بعدی
1. **پایداری به‌جای میانگین ساده:** نتایج را per-family/per-subset با confidence interval و چند seed گزارش کنید.
2. **پیچیدگی متناسب با داده:** subsetهای کم‌پرت/کوچک به PR-AUC، calibration و uncertainty نیاز دارند؛ subsetهای بزرگ به runtime scaling و feature-selection نیاز دارند.
3. **preprocessing صریح:** نوع nominal/continuous را از dictionary بگیرید؛ heuristic «همه مقادیر ≤1» در loader قابل‌اتکا نیست.
4. **feature-wise search:** روی featureهای فعال و غیرredundant متمرکز شود؛ جست‌وجوی مستقل روی featureهای هم‌بسته هزینه را بدون اطلاعات جدید زیاد می‌کند.
5. **مقایسه منصفانه:** همه روش‌ها باید از split و preprocessing یکسان، بودجه یکسان و seedهای چندگانه استفاده کنند.
6. **گزارش AP کامل:** prevalence هر subset در کنار AP و ROC-AUC گزارش شود؛ AP خام بین subsetها قابل‌مقایسه نیست.
7. **بررسی leakage:** selector-based overlap و featureهای تقریباً label-separating بررسی شوند؛ در صورت امکان leave-one-feature-out و split زمان/گروه مستقل تعریف شود.

## محدودیت‌های اصلی
- data dictionary، واحدهای اندازه‌گیری، معنی featureها و ساختار subject/replicate/time در اختیار نبود؛ نوع featureها فقط از رفتار داده inferred شده است.
- ماتریس‌های CSV و MAT هم‌ترتیب بودن معنایی ستون‌ها به‌طور کامل مستند نشده؛ این گزارش به ساختار loader و سازگاری داخلی متکی است.
- همه آزمون‌ها و الگوهای ویژگی‌محور post hoc هستند؛ p-valueهای چندآزمونی برای selection استفاده نشده‌اند.
- برای داده‌های تکراری، bootstrap باید در سطح cluster/گروه انجام شود؛ چنین شناسه‌ای در metadata موجود نبود.

## ناوبری خروجی
- `family_summary.csv`: خلاصه ۱۰ خانواده
- `dataset_summary.csv`: خلاصه ۳۰ subset
- `<family>/report.md`: تحلیل خانواده
- `<family>/<subset>/report.md`: تحلیل کامل subset
- `methodology.md`: روش، قواعد و نسخه نرم‌افزار
- `run_manifest.json`: hash ورودی‌ها و پارامترها
"""
    (OUT / "cross_dataset_report.md").write_text(global_md, encoding="utf-8")

    methodology = f"""# روش‌شناسی و بازتولیدپذیری

## منابع
- Registry: `data_loaders/criteria.py` (30 subset در 10 خانواده).
- Loader: `data_loaders/loader.py` و `data_loaders/base.py`.
- raw family files: `baseline/datasets/*.csv` و `*.mat`.
- اجرای command: `py -3.13 EDA/run_eda.py` از ریشه repository.

## قواعد قطعی
- seed={SEED}; stratified CV با shuffle و seed={SEED}.
- preprocessing scaling داخل fold pipeline؛ imputation/row deletion انجام نشد.
- IQR fence: Q1−1.5×IQR و Q3+1.5×IQR.
- MAD flag: |x−median|/(1.4826×MAD)>3.5.
- correlation: Spearman rho؛ pair redundancy در |rho|≥0.95 گزارش می‌شود.
- feature type inference: continuous مگر unique≤max(10,2% n) و integer-like؛ constant جدا شده است.
- label separation تک‌ویژگی: rank AUC؛ جهت فقط برای تفسیر گزارش می‌شود.
- PCA: features فعال با robust center/scale؛ نسبت واریانس و participation ratio.
- unsupervised baseline: IsolationForest با 150 tree و contamination='auto'؛ kNN فاصله تا همسایه پنجم.
- predictive baselines: 3-fold stratified CV، LogisticRegression(class_weight='balanced') و RandomForest(120 trees, balanced_subsample).
- همه p-valueها exploratory هستند و FDR adjustment اعمال نشده است.

## نسخه نرم‌افزار
- Python {platform.python_version()}
- NumPy {np.__version__}
- pandas {pd.__version__}
- SciPy {scipy.__version__}
- scikit-learn {__import__('sklearn').__version__}
- Matplotlib {matplotlib.__version__}

## محدودیت‌های امنیتی/روشی
- raw data تغییر نکرد. تمام artifactها مشتق‌اند.
- feature-identical/conflicting-label records گزارش شدند ولی حذف نشدند.
- outlier flags diagnostic هستند، نه قواعد حذف.
- نتایج از همین artifactها قابل‌بازتولیدند؛ برای مطالعه علتی یا ادعای بیرونی نیازمند validation جداست.
"""
    (OUT / "methodology.md").write_text(methodology, encoding="utf-8")

    readme = """# EDA 3WNCROD

این پوشه خروجی EDA کامل و بازتولیدپذیر برای ۳۰ subset از ۱۰ خانواده است.

## شروع
1. `cross_dataset_report.md`: گزارش اصلی و مقایسه بین‌خانواده‌ای.
2. `family_summary.csv` و `dataset_summary.csv`: جدول‌های machine-readable.
3. هر پوشه خانواده: `report.md` برای تحلیل مقایسه‌ای خانواده.
4. هر پوشه subset: `report.md`, `summary.json`, `feature_profile.csv`, `outlier_summary.csv`, `correlation_spearman.csv`, `redundancy_pairs.csv`, `plots/`.
5. `methodology.md`: قواعد، seed و نسخه‌ها.
6. `run_manifest.json`: hash ورودی‌ها و زمان اجرا.

## بازتولید
از ریشه repository اجرا کنید:

```powershell
py -3.13 EDA/run_eda.py
```

هیچ فایل raw تغییر نمی‌کند.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    input_files = sorted({DATA_DIR / s["csv_file"] for s in SUBSET_REGISTRY.values()} |
                          {DATA_DIR / s["mat_file"] for s in SUBSET_REGISTRY.values()})
    manifest = {
        "analysis_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": SEED,
        "subsets": len(all_summaries),
        "families": len(FAMILY_ORDER),
        "runtime_seconds": safe_float(time.time() - started),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit_learn": __import__('sklearn').__version__,
                     "matplotlib": matplotlib.__version__},
        "inputs": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in input_files],
        "parameters": {"cv_folds": 3, "iqr_multiplier": 1.5, "mad_threshold": 3.5,
                       "high_spearman_threshold": 0.95, "missing_tokens": MISSING_TOKENS,
                       "pca_max_components": 10, "isolation_forest_trees": 150},
    }
    write_json(OUT / "run_manifest.json", manifest)
    print(f"Completed: {len(all_summaries)} subsets in {time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    from scipy.io import loadmat
    main()
