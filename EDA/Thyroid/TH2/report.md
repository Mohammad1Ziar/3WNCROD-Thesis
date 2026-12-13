# EDA عمیق — TH2 (Thyroid)

## خلاصه اجرایی
- واحد مشاهده: هر سطر یک نمونه/رکورد مستقل در benchmark انتخاب‌شده است؛ تکرار subject/cluster/time در metadata موجود نیست.
- ابعاد زیرمجموعه: **3,676 نمونه × 6 ویژگی**؛ پرت: **93 (2.53%)**، عادی: **3,583**.
- نرخ داده گمشده در MAT: **0** سلول؛ مقادیر نامتناهی: **0**.
- ویژگی‌های ثابت: **0**؛ تقریباً هم‌بسته (|ρ|≥0.95): **0 جفت**.
- بیشترین تمایز تک‌ویژگی: **AUC=0.997**؛ این مقدار جهت‌دار و بدون tuning گزارش شده است.
- IsolationForest (exploratory): ROC-AUC=0.979، AP=0.619.
- baseline نظارت‌شده با preprocessing داخل fold: RF ROC-AUC=1.000، AP=0.979؛ Logistic ROC-AUC=0.998.
- PCA: PC1=0.980، PC2=0.009، ابعاد مؤثر مشارکتی=1.04.

## کیفیت داده و اعتبار loader
- تطابق کامل زیرمجموعه، برچسب و feature matrix با `load_subset(validate=True)` بررسی شد: **سازگار**.
- CSV منبع انتخاب سطر است؛ MAT منبع feature/label نهایی است. تطبیق معنایی ستون‌ها به data dictionary نیاز دارد و از خود داده قابل اثبات نیست.
- loader تعداد 6 ویژگی را با قاعده «همه مقادیر ≤1» MinMax می‌کند؛ از این تعداد 6 continuous و 0 categorical/ordinal تشخیص داده شد. نوع واقعی باید از dictionary صریح بیاید.
- هیچ مقدار پرت، رکورد یا سلولی حذف/جایگزین نشده است. flagها فقط diagnostic هستند.

## آمار ویژگی‌های برجسته
| feature | inferred_type | n_unique | missing_rate | mean | std | median | min | max | auc_direction_corrected | standardized_mean_difference | ks_statistic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | continuous | 267 | 0.0000 | 0.1723 | 0.0428 | 0.1721 | 0.0000 | 0.3000 | 0.9966 | -2.4646 | 0.9849 |
| 1 | continuous | 279 | 0.0000 | 0.0092 | 0.0445 | 0.0030 | 0.0000 | 1.0000 | 0.9923 | 0.8048 | 0.9272 |
| 3 | continuous | 218 | 0.0000 | 0.2428 | 0.0708 | 0.2407 | 0.0000 | 0.6986 | 0.9873 | -2.0900 | 0.9005 |
| 2 | continuous | 61 | 0.0000 | 0.1835 | 0.0628 | 0.1907 | 0.0000 | 0.7163 | 0.8714 | -1.1572 | 0.6404 |
| 4 | continuous | 139 | 0.0000 | 0.3782 | 0.0870 | 0.3756 | 0.0000 | 1.0000 | 0.6061 | 0.1656 | 0.2505 |
| 0 | continuous | 92 | 0.0000 | 0.5429 | 0.2036 | 0.5699 | 0.0000 | 1.0000 | 0.5203 | -0.0622 | 0.0795 |

## پرت‌های تک‌ویژگی و اثر آن‌ها
- نرخ median flag بر اساس IQR در ویژگی‌ها: **5.51%**.
- flagهای IQR/MAD برای یک ویژگی ممکن است outlier واقعی، داده پرت یا صرفاً دنباله توزیع باشند؛ هیچ‌کدام مبنای حذف خودکار نیستند.
- enrichment زیر نسبت flag در کلاس outlier به normal است؛ 1 یعنی تفاوتی مشاهده نشده.

| feature | iqr_flag_rate | mad_flag_rate | combined_flag_rate | normal_flag_rate | outlier_flag_rate | outlier_enrichment |
| --- | --- | --- | --- | --- | --- | --- |
| 2.0000 | 0.1107 | 0.0626 | 0.1107 | 0.1002 | 0.5161 | 5.1512 |
| 1.0000 | 0.1104 | 0.0911 | 0.1104 | 0.0874 | 1.0000 | 11.4473 |
| 4.0000 | 0.0582 | 0.0337 | 0.0582 | 0.0581 | 0.0645 | 1.1114 |
| 5.0000 | 0.0520 | 0.0188 | 0.0520 | 0.0335 | 0.7634 | 22.7951 |
| 3.0000 | 0.0462 | 0.0207 | 0.0462 | 0.0321 | 0.5914 | 18.4259 |
| 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | NA |

## تکرار، ابهام برچسب و ساختار
- ردیف‌های feature-identical: **163** در **47** گروه.
- گروه‌های feature-identical با برچسب متفاوت: **0** گروه / **0** ردیف.
- AP=1 با این گروه‌ها می‌تواند ناشی از tie و رتبه‌بندی محدود باشد؛ برای ادعای عملکرد، tie-aware metrics و تکرار split لازم است.

## نشت، وابستگی و اعتبار داخلی
- split پیش از scale/fit انجام شده و scaler داخل pipeline هر fold قرار گرفته است.
- همبستگی‌ها اکتشافی‌اند و برای انتخاب feature پس از دیدن label محاسبه شده‌اند؛ استفاده confirmatory نیازمند split/holdout جدا است.
- featureهای selector هر subset ممکن است خودشان feature باشند؛ AUC بالای selector-column باید با leave-one-feature-out بررسی شود.
- p-valueهای KS صرفاً diagnostic هستند و در 30 subset × 167 feature چندآزمونی‌اند.

## توصیه‌های عملی برای الگوریتم
- IsolationForest در این subset توان تفکیک بالایی دارد؛ آن را به‌عنوان baseline/ensemble member و نه اثبات برتری گزارش کنید.
- یک ویژگی تقریباً label-separating است؛ احتمال نشت target، ساخت benchmark یا تعریف subset را بررسی کنید و گزارش leave-one-feature-out ارائه دهید.
- یادگیرنده نظارت‌شده پایه AP بسیار بالایی دارد؛ مراقب capacity، overfitting و تفاوت train/test باشید و feature-wise search را با baseline هم‌بودجه مقایسه کنید.
- ابعاد مؤثر کمتر از تعداد ویژگی‌هاست؛ کاهش بُعد یا regularization می‌تواند جست‌وجوی λ را کارآمدتر کند.

## مصنوعات
- `feature_profile.csv`: آمار کامل همه ویژگی‌ها
- `outlier_summary.csv`: flagهای IQR/MAD و enrichment کلاسی
- `correlation_spearman.csv`: ماتریس همبستگی Spearman
- `redundancy_pairs.csv`: جفت‌های redundant
- `summary.json`: خلاصه machine-readable
- `plots/`: تعادل کلاس، PCA، AUC تک‌ویژگی، heatmap و توزیع‌ها
