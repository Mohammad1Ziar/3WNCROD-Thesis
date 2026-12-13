# جمع‌بندی EDA خانواده Mammography

این خانواده شامل 3 subset است: MA1, MA2, MA3.

## جدول مقایسه
| subset | n_samples | n_features | n_outliers | outlier_rate | max_univariate_auc | pc1_variance | effective_dimension | rf_ap_mean | rf_auc_mean | n_high_correlation_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA1 | 10951 | 6 | 204 | 0.0186 | 0.8544 | 0.5762 | 2.4435 | 0.6553 | 0.9011 | 0 |
| MA2 | 10098 | 6 | 76 | 0.0075 | 0.7435 | 0.5538 | 2.5361 | 0.2713 | 0.7459 | 0 |
| MA3 | 8263 | 6 | 54 | 0.0065 | 0.8313 | 0.5639 | 2.5006 | 0.4451 | 0.7755 | 1 |

## هم‌پوشانی subsetها
- Jaccard در فایل `subset_overlap_jaccard.csv` و نمودار `plots/subset_overlap.png` آمده است.
- union سطرهای subsetها: **11,150**؛ این union الزاماً یک benchmark مستقل نیست.

## یافته‌های قابل‌اتکا
- کمترین/بیشترین نرخ پرت بین subsetها: **0.65% / 1.86%**.
- میانگین AP جنگل تصادفی با CV و scaling داخل fold: **0.457**؛ این baseline توصیفی است، نه اثبات برتری 3WNCROD.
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
