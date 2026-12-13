# روش‌شناسی و بازتولیدپذیری

## منابع
- Registry: `data_loaders/criteria.py` (30 subset در 10 خانواده).
- Loader: `data_loaders/loader.py` و `data_loaders/base.py`.
- raw family files: `baseline/datasets/*.csv` و `*.mat`.
- اجرای command: `py -3.13 EDA/run_eda.py` از ریشه repository.

## قواعد قطعی
- seed=42; stratified CV با shuffle و seed=42.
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
- Python 3.13.12
- NumPy 2.1.3
- pandas 2.2.3
- SciPy 1.18.1
- scikit-learn 1.9.1
- Matplotlib 3.9.3

## محدودیت‌های امنیتی/روشی
- raw data تغییر نکرد. تمام artifactها مشتق‌اند.
- feature-identical/conflicting-label records گزارش شدند ولی حذف نشدند.
- outlier flags diagnostic هستند، نه قواعد حذف.
- نتایج از همین artifactها قابل‌بازتولیدند؛ برای مطالعه علتی یا ادعای بیرونی نیازمند validation جداست.
