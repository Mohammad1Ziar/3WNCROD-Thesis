# EDA عمیق — TH1 (Thyroid)

## خلاصه اجرایی
- واحد مشاهده: هر سطر یک نمونه/رکورد مستقل در benchmark انتخاب‌شده است؛ تکرار subject/cluster/time در metadata موجود نیست.
- ابعاد زیرمجموعه: **3,766 نمونه × 6 ویژگی**؛ پرت: **87 (2.31%)**، عادی: **3,679**.
- نرخ داده گمشده در MAT: **0** سلول؛ مقادیر نامتناهی: **0**.
- ویژگی‌های ثابت: **0**؛ تقریباً هم‌بسته (|ρ|≥0.95): **0 جفت**.
- بیشترین تمایز تک‌ویژگی: **AUC=0.997**؛ این مقدار جهت‌دار و بدون tuning گزارش شده است.
- IsolationForest (exploratory): ROC-AUC=0.977، AP=0.497.
- baseline نظارت‌شده با preprocessing داخل fold: RF ROC-AUC=0.999، AP=0.952؛ Logistic ROC-AUC=0.997.
- PCA: PC1=0.940، PC2=0.028، ابعاد مؤثر مشارکتی=1.13.

## کیفیت داده و اعتبار loader
- تطابق کامل زیرمجموعه، برچسب و feature matrix با `load_subset(validate=True)` بررسی شد: **سازگار**.
- CSV منبع انتخاب سطر است؛ MAT منبع feature/label نهایی است. تطبیق معنایی ستون‌ها به data dictionary نیاز دارد و از خود داده قابل اثبات نیست.
- loader تعداد 6 ویژگی را با قاعده «همه مقادیر ≤1» MinMax می‌کند؛ از این تعداد 6 continuous و 0 categorical/ordinal تشخیص داده شد. نوع واقعی باید از dictionary صریح بیاید.
- هیچ مقدار پرت، رکورد یا سلولی حذف/جایگزین نشده است. flagها فقط diagnostic هستند.

## آمار ویژگی‌های برجسته
| feature | inferred_type | n_unique | missing_rate | mean | std | median | min | max | auc_direction_corrected | standardized_mean_difference | ks_statistic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | continuous | 320 | 0.0000 | 0.1775 | 0.0546 | 0.1738 | 0.0000 | 1.0000 | 0.9965 | -2.0879 | 0.9853 |
| 1 | continuous | 274 | 0.0000 | 0.0076 | 0.0270 | 0.0030 | 0.0000 | 0.4453 | 0.9918 | 1.1463 | 0.9277 |
| 3 | continuous | 240 | 0.0000 | 0.2486 | 0.0803 | 0.2430 | 0.0000 | 1.0000 | 0.9869 | -1.9293 | 0.8997 |
| 2 | continuous | 72 | 0.0000 | 0.1870 | 0.0703 | 0.1907 | 0.0000 | 1.0000 | 0.8732 | -1.1254 | 0.6509 |
| 4 | continuous | 141 | 0.0000 | 0.3768 | 0.0874 | 0.3756 | 0.0000 | 1.0000 | 0.5896 | 0.1331 | 0.2242 |
| 0 | continuous | 93 | 0.0000 | 0.5435 | 0.2035 | 0.5699 | 0.0000 | 1.0000 | 0.5036 | -0.0128 | 0.0765 |

## پرت‌های تک‌ویژگی و اثر آن‌ها
- نرخ median flag بر اساس IQR در ویژگی‌ها: **6.25%**.
- flagهای IQR/MAD برای یک ویژگی ممکن است outlier واقعی، داده پرت یا صرفاً دنباله توزیع باشند؛ هیچ‌کدام مبنای حذف خودکار نیستند.
- enrichment زیر نسبت flag در کلاس outlier به normal است؛ 1 یعنی تفاوتی مشاهده نشده.

| feature | iqr_flag_rate | mad_flag_rate | combined_flag_rate | normal_flag_rate | outlier_flag_rate | outlier_enrichment |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | 0.1136 | 0.0847 | 0.1136 | 0.0927 | 1.0000 | 10.7889 |
| 2.0000 | 0.0900 | 0.0704 | 0.0900 | 0.0807 | 0.4828 | 5.9800 |
| 5.0000 | 0.0666 | 0.0369 | 0.0666 | 0.0519 | 0.6897 | 13.2840 |
| 4.0000 | 0.0584 | 0.0343 | 0.0584 | 0.0582 | 0.0690 | 1.1856 |
| 3.0000 | 0.0555 | 0.0289 | 0.0555 | 0.0432 | 0.5747 | 13.2979 |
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
