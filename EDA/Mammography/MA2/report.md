# EDA عمیق — MA2 (Mammography)

## خلاصه اجرایی
- واحد مشاهده: هر سطر یک نمونه/رکورد مستقل در benchmark انتخاب‌شده است؛ تکرار subject/cluster/time در metadata موجود نیست.
- ابعاد زیرمجموعه: **10,098 نمونه × 6 ویژگی**؛ پرت: **76 (0.75%)**، عادی: **10,022**.
- نرخ داده گمشده در MAT: **0** سلول؛ مقادیر نامتناهی: **0**.
- ویژگی‌های ثابت: **0**؛ تقریباً هم‌بسته (|ρ|≥0.95): **0 جفت**.
- بیشترین تمایز تک‌ویژگی: **AUC=0.743**؛ این مقدار جهت‌دار و بدون tuning گزارش شده است.
- IsolationForest (exploratory): ROC-AUC=0.741، AP=0.039.
- baseline نظارت‌شده با preprocessing داخل fold: RF ROC-AUC=0.746، AP=0.271؛ Logistic ROC-AUC=0.827.
- PCA: PC1=0.554، PC2=0.272، ابعاد مؤثر مشارکتی=2.54.

## کیفیت داده و اعتبار loader
- تطابق کامل زیرمجموعه، برچسب و feature matrix با `load_subset(validate=True)` بررسی شد: **سازگار**.
- CSV منبع انتخاب سطر است؛ MAT منبع feature/label نهایی است. تطبیق معنایی ستون‌ها به data dictionary نیاز دارد و از خود داده قابل اثبات نیست.
- loader تعداد 6 ویژگی را با قاعده «همه مقادیر ≤1» MinMax می‌کند؛ از این تعداد 6 continuous و 0 categorical/ordinal تشخیص داده شد. نوع واقعی باید از dictionary صریح بیاید.
- هیچ مقدار پرت، رکورد یا سلولی حذف/جایگزین نشده است. flagها فقط diagnostic هستند.

## آمار ویژگی‌های برجسته
| feature | inferred_type | n_unique | missing_rate | mean | std | median | min | max | auc_direction_corrected | standardized_mean_difference | ks_statistic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | continuous | 2461 | 0.0000 | 0.0722 | 0.0924 | 0.0000 | 0.0000 | 1.0000 | 0.7435 | 0.6289 | 0.4903 |
| 0 | continuous | 4877 | 0.0000 | 0.0234 | 0.0317 | 0.0199 | 0.0000 | 1.0000 | 0.7429 | 0.5391 | 0.4156 |
| 5 | continuous | 529 | 0.0000 | 0.2873 | 0.3390 | 0.0000 | 0.0000 | 1.0000 | 0.7031 | 0.5034 | 0.3447 |
| 1 | continuous | 849 | 0.0000 | 0.0834 | 0.1816 | 0.0111 | 0.0000 | 1.0000 | 0.6426 | -0.0469 | 0.3556 |
| 4 | continuous | 1052 | 0.0000 | 0.0053 | 0.0131 | 0.0000 | 0.0000 | 0.0574 | 0.5482 | 0.2027 | 0.1409 |
| 2 | continuous | 160 | 0.0000 | 0.0202 | 0.0347 | 0.0120 | 0.0000 | 1.0000 | 0.5250 | -0.2096 | 0.2340 |

## پرت‌های تک‌ویژگی و اثر آن‌ها
- نرخ median flag بر اساس IQR در ویژگی‌ها: **3.72%**.
- flagهای IQR/MAD برای یک ویژگی ممکن است outlier واقعی، داده پرت یا صرفاً دنباله توزیع باشند؛ هیچ‌کدام مبنای حذف خودکار نیستند.
- enrichment زیر نسبت flag در کلاس outlier به normal است؛ 1 یعنی تفاوتی مشاهده نشده.

| feature | iqr_flag_rate | mad_flag_rate | combined_flag_rate | normal_flag_rate | outlier_flag_rate | outlier_enrichment |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | 0.1394 | 0.2470 | 0.2470 | 0.2466 | 0.3026 | 1.2274 |
| 4.0000 | 0.1562 | 0.0000 | 0.1562 | 0.1556 | 0.2368 | 1.5225 |
| 2.0000 | 0.0506 | 0.0433 | 0.0506 | 0.0509 | 0.0132 | 0.2586 |
| 0.0000 | 0.0238 | 0.0115 | 0.0238 | 0.0225 | 0.1974 | 8.7912 |
| 3.0000 | 0.0028 | 0.0000 | 0.0028 | 0.0017 | 0.1447 | 85.3266 |
| 5.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | NA |

## تکرار، ابهام برچسب و ساختار
- ردیف‌های feature-identical: **3,338** در **3** گروه.
- گروه‌های feature-identical با برچسب متفاوت: **1** گروه / **3,329** ردیف.
- AP=1 با این گروه‌ها می‌تواند ناشی از tie و رتبه‌بندی محدود باشد؛ برای ادعای عملکرد، tie-aware metrics و تکرار split لازم است.

## نشت، وابستگی و اعتبار داخلی
- split پیش از scale/fit انجام شده و scaler داخل pipeline هر fold قرار گرفته است.
- همبستگی‌ها اکتشافی‌اند و برای انتخاب feature پس از دیدن label محاسبه شده‌اند؛ استفاده confirmatory نیازمند split/holdout جدا است.
- featureهای selector هر subset ممکن است خودشان feature باشند؛ AUC بالای selector-column باید با leave-one-feature-out بررسی شود.
- p-valueهای KS صرفاً diagnostic هستند و در 30 subset × 167 feature چندآزمونی‌اند.

## توصیه‌های عملی برای الگوریتم
- کلاس پرت بسیابیز است؛ class weighting، bootstrap confidence intervals و thresholding بر مبنای PR-AUC را ترجیح دهید.
- گروه‌های feature-identical با برچسب متفاوت وجود دارند؛ AUC کاملاً ۱ ممکن است ناشی از محدودیت رتبه‌بندی باشد، نه توان تفکیک واقعی.

## مصنوعات
- `feature_profile.csv`: آمار کامل همه ویژگی‌ها
- `outlier_summary.csv`: flagهای IQR/MAD و enrichment کلاسی
- `correlation_spearman.csv`: ماتریس همبستگی Spearman
- `redundancy_pairs.csv`: جفت‌های redundant
- `summary.json`: خلاصه machine-readable
- `plots/`: تعادل کلاس، PCA، AUC تک‌ویژگی، heatmap و توزیع‌ها
