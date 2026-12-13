# EDA 3WNCROD

این پوشه خروجی EDA کامل و بازتولیدپذیر برای ۳۰ subset از ۱۰ خانواده است.

## شروع
1. `cross_dataset_report.md`: گزارش اصلی و مقایسه بین‌خانواده‌ای.
2. `family_summary.csv` و `dataset_summary.csv`: جدول‌های machine-readable.
3. هر پوشه خانواده: `report.md` برای تحلیل مقایسه‌ای خانواده.
4. هر پوشه subset: `report.md`, `summary.json`, `feature_profile.csv`, `outlier_summary.csv`, `correlation_spearman.csv`, `redundancy_pairs.csv`, `plots/`.
5. `idea_prioritization.md`: اولویت‌بندی ایده‌های بعدی بر اساس شواهد EDA.
6. `methodology.md`: قواعد، seed و نسخه‌ها.
7. `VALIDATION.md`: نتایج ممیزی artifactها و محدودیت‌های باقی‌مانده.
8. `run_manifest.json`: hash ورودی‌ها و زمان اجرا.

## بازتولید
از ریشه repository اجرا کنید:

```powershell
py -3.13 EDA/run_eda.py
```

هیچ فایل raw تغییر نمی‌کند.
