# EDA عمیق — TH3 (Thyroid)

## خلاصه اجرایی
- واحد مشاهده: هر سطر یک نمونه/رکورد مستقل در benchmark انتخاب‌شده است؛ تکرار subject/cluster/time در metadata موجود نیست.
- ابعاد زیرمجموعه: **3,530 نمونه × 6 ویژگی**؛ پرت: **83 (2.35%)**، عادی: **3,447**.
- نرخ داده گمشده در MAT: **0** سلول؛ مقادیر نامتناهی: **0**.
- ویژگی‌های ثابت: **0**؛ تقریباً هم‌بسته (|ρ|≥0.95): **0 جفت**.
- بیشترین تمایز تک‌ویژگی: **AUC=0.997**؛ این مقدار جهت‌دار و بدون tuning گزارش شده است.
- IsolationForest (exploratory): ROC-AUC=0.981، AP=0.500.
- baseline نظارت‌شده با preprocessing داخل fold: RF ROC-AUC=0.999، AP=0.980؛ Logistic ROC-AUC=0.998.
- PCA: PC1=0.971، PC2=0.014، ابعاد مؤثر مشارکتی=1.06.

## کیفیت داده و اعتبار loader
- تطابق کامل زیرمجموعه، برچسب و feature matrix با `load_subset(validate=True)` بررسی شد: **سازگار**.
- CSV منبع انتخاب سطر است؛ MAT منبع feature/label نهایی است. تطبیق معنایی ستون‌ها به data dictionary نیاز دارد و از خود داده قابل اثبات نیست.
- loader تعداد 6 ویژگی را با قاعده «همه مقادیر ≤1» MinMax می‌کند؛ از این تعداد 6 continuous و 0 categorical/ordinal تشخیص داده شد. نوع واقعی باید از dictionary صریح بیاید.
- هیچ مقدار پرت، رکورد یا سلولی حذف/جایگزین نشده است. flagها فقط diagnostic هستند.

## آمار ویژگی‌های برجسته
| feature | inferred_type | n_unique | missing_rate | mean | std | median | min | max | auc_direction_corrected | standardized_mean_difference | ks_statistic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | continuous | 319 | 0.0000 | 0.1785 | 0.0552 | 0.1754 | 0.0000 | 1.0000 | 0.9971 | -2.1255 | 0.9861 |
| 3 | continuous | 225 | 0.0000 | 0.2421 | 0.0745 | 0.2360 | 0.0000 | 1.0000 | 0.9929 | -2.0904 | 0.9360 |
| 1 | continuous | 273 | 0.0000 | 0.0084 | 0.0391 | 0.0030 | 0.0000 | 1.0000 | 0.9928 | 0.8230 | 0.9301 |
| 2 | continuous | 69 | 0.0000 | 0.1817 | 0.0655 | 0.1907 | 0.0000 | 1.0000 | 0.8717 | -1.1316 | 0.6452 |
| 4 | continuous | 79 | 0.0000 | 0.3614 | 0.0620 | 0.3709 | 0.0000 | 0.4977 | 0.6054 | 0.2058 | 0.2478 |
| 0 | continuous | 93 | 0.0000 | 0.5509 | 0.2024 | 0.5806 | 0.0000 | 1.0000 | 0.5367 | -0.0989 | 0.1054 |

## پرت‌های تک‌ویژگی و اثر آن‌ها
- نرخ median flag بر اساس IQR در ویژگی‌ها: **6.18%**.
- flagهای IQR/MAD برای یک ویژگی ممکن است outlier واقعی، داده پرت یا صرفاً دنباله توزیع باشند؛ هیچ‌کدام مبنای حذف خودکار نیستند.
- enrichment زیر نسبت flag در کلاس outlier به normal است؛ 1 یعنی تفاوتی مشاهده نشده.

| feature | iqr_flag_rate | mad_flag_rate | combined_flag_rate | normal_flag_rate | outlier_flag_rate | outlier_enrichment |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | 0.1116 | 0.0850 | 0.1116 | 0.0902 | 1.0000 | 11.0836 |
| 2.0000 | 0.1034 | 0.0589 | 0.1034 | 0.0928 | 0.5422 | 5.8402 |
| 5.0000 | 0.0680 | 0.0374 | 0.0680 | 0.0519 | 0.7349 | 14.1527 |
| 3.0000 | 0.0555 | 0.0272 | 0.0555 | 0.0412 | 0.6506 | 15.7931 |
| 4.0000 | 0.0144 | 0.0082 | 0.0144 | 0.0142 | 0.0241 | 1.6951 |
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
