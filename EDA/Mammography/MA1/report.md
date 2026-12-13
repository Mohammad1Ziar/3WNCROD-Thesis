# EDA عمیق — MA1 (Mammography)

## خلاصه اجرایی
- واحد مشاهده: هر سطر یک نمونه/رکورد مستقل در benchmark انتخاب‌شده است؛ تکرار subject/cluster/time در metadata موجود نیست.
- ابعاد زیرمجموعه: **10,951 نمونه × 6 ویژگی**؛ پرت: **204 (1.86%)**، عادی: **10,747**.
- نرخ داده گمشده در MAT: **0** سلول؛ مقادیر نامتناهی: **0**.
- ویژگی‌های ثابت: **0**؛ تقریباً هم‌بسته (|ρ|≥0.95): **0 جفت**.
- بیشترین تمایز تک‌ویژگی: **AUC=0.854**؛ این مقدار جهت‌دار و بدون tuning گزارش شده است.
- IsolationForest (exploratory): ROC-AUC=0.838، AP=0.096.
- baseline نظارت‌شده با preprocessing داخل fold: RF ROC-AUC=0.901، AP=0.655؛ Logistic ROC-AUC=0.909.
- PCA: PC1=0.576، PC2=0.255، ابعاد مؤثر مشارکتی=2.44.

## کیفیت داده و اعتبار loader
- تطابق کامل زیرمجموعه، برچسب و feature matrix با `load_subset(validate=True)` بررسی شد: **سازگار**.
- CSV منبع انتخاب سطر است؛ MAT منبع feature/label نهایی است. تطبیق معنایی ستون‌ها به data dictionary نیاز دارد و از خود داده قابل اثبات نیست.
- loader تعداد 6 ویژگی را با قاعده «همه مقادیر ≤1» MinMax می‌کند؛ از این تعداد 6 continuous و 0 categorical/ordinal تشخیص داده شد. نوع واقعی باید از dictionary صریح بیاید.
- هیچ مقدار پرت، رکورد یا سلولی حذف/جایگزین نشده است. flagها فقط diagnostic هستند.

## آمار ویژگی‌های برجسته
| feature | inferred_type | n_unique | missing_rate | mean | std | median | min | max | auc_direction_corrected | standardized_mean_difference | ks_statistic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | continuous | 2632 | 0.0000 | 0.0766 | 0.0869 | 0.0000 | 0.0000 | 0.2736 | 0.8544 | 1.0481 | 0.6342 |
| 5 | continuous | 547 | 0.0000 | 0.3198 | 0.3454 | 0.0000 | 0.0000 | 1.0000 | 0.8486 | 0.9182 | 0.6130 |
| 4 | continuous | 1683 | 0.0000 | 0.0149 | 0.0370 | 0.0000 | 0.0000 | 0.5888 | 0.8438 | 0.9964 | 0.6484 |
| 0 | continuous | 5294 | 0.0000 | 0.0235 | 0.0299 | 0.0206 | 0.0000 | 1.0000 | 0.7226 | 0.3806 | 0.4011 |
| 1 | continuous | 870 | 0.0000 | 0.0821 | 0.1775 | 0.0127 | 0.0000 | 1.0000 | 0.6078 | -0.1716 | 0.3261 |
| 2 | continuous | 159 | 0.0000 | 0.0196 | 0.0328 | 0.0120 | 0.0000 | 1.0000 | 0.5626 | -0.2909 | 0.2770 |

## پرت‌های تک‌ویژگی و اثر آن‌ها
- نرخ median flag بر اساس IQR در ویژگی‌ها: **3.30%**.
- flagهای IQR/MAD برای یک ویژگی ممکن است outlier واقعی، داده پرت یا صرفاً دنباله توزیع باشند؛ هیچ‌کدام مبنای حذف خودکار نیستند.
- enrichment زیر نسبت flag در کلاس outlier به normal است؛ 1 یعنی تفاوتی مشاهده نشده.

| feature | iqr_flag_rate | mad_flag_rate | combined_flag_rate | normal_flag_rate | outlier_flag_rate | outlier_enrichment |
| --- | --- | --- | --- | --- | --- | --- |
| 4.0000 | 0.2350 | 0.0000 | 0.2350 | 0.2248 | 0.7745 | 3.4452 |
| 1.0000 | 0.1323 | 0.2268 | 0.2268 | 0.2287 | 0.1275 | 0.5572 |
| 2.0000 | 0.0457 | 0.0392 | 0.0457 | 0.0465 | 0.0049 | 0.1054 |
| 0.0000 | 0.0202 | 0.0121 | 0.0202 | 0.0201 | 0.0245 | 1.2195 |
| 3.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | NA |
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
