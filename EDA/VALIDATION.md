# اعتبارسنجی خروجی EDA

تاریخ اجرا: 2026-12-13  
زمان pipeline: 232.9 ثانیه  
Python: 3.13.12؛ seed: 42

## کنترل‌های ساختاری

- تعداد `summary.json` در سطح subset: **30**
- تعداد گزارش subset: **30**
- تعداد گزارش خانواده: **10**
- تعداد ردیف `dataset_summary.csv`: **30**
- تعداد خانواده در `dataset_summary.csv`: **10**
- تعداد ردیف `family_summary.csv`: **10**
- تعداد نمودار subset: **180** (6 نمودار برای هر subset)
- تعداد کل نمودارها: **210**
- تعداد ورودی‌های hash‌شده در manifest: **20** (10 CSV و 10 MAT)

## کنترل‌های داده و registry

- هر 30 subset با `load_subset(validate=True)` بدون خطا بارگذاری شد.
- تعداد نمونه و تعداد outlier همه‌ی subsetها با `SUBSET_REGISTRY` مطابق بود: **mismatch صفر**.
- انتخاب سطر subset، برچسب و feature matrix با loader تطبیق داده شد.
- scaling سراسری loader به‌صورت مستقل بازسازی و با خروجی loader تطبیق داده شد.
- سلول گمشده در feature matrixها: **0**
- مقدار نامتناهی: **0**
- گروه feature-identical با برچLAB متفاوت: **3 گروه**، همگی در subsetهای Mammography.

## کنترل‌های محاسباتی

- split پیش از scaling انجام شده؛ scaler داخل pipeline هر fold قرار گرفته است.
- همه‌ی baselineهای نظارت‌شده stratified و با seed ثابت اجرا شدند.
- outlierها حذف، جایگزین یا impute نشدند.
- هیچ فایل در `baseline/datasets` یا `data_loaders` تغییر نکرد.
- artifactهای EDA همگی مشتق و در پوشه‌ی `EDA` هستند.

## هشدارهای باقی‌مانده

- skewness/kurtosis برای featureهای تقریباً ثابت warning numerical precision دارد؛ این featureها constant یا near-constant هستند و نباید مبنای selection قرار گیرند.
- data dictionary و شناسه‌ی subject/cluster/time موجود نبود؛ نوع featureها فقط از رفتار داده inferred شده است.
- AUC تک‌feature، KS و الگوهای feature selection پس از مشاهده‌ی label محاسبه شده‌اند و اکتشافی هستند.
- p-valueهای KS تعدیل چندآزمونی نشده‌اند و برای confirmatory selection استفاده نشده‌اند.
- baselineهای RF/Logistic supervised هستند و benchmark سختی‌اند، نه مقایسه‌ی هم‌سطح با 3WNCROD.
