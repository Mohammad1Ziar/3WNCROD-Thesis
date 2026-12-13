# جمع‌بندی EDA خانواده Musk

این خانواده شامل 3 subset است: MU1, MU2, MU3.

## جدول مقایسه
| subset | n_samples | n_features | n_outliers | outlier_rate | max_univariate_auc | pc1_variance | effective_dimension | rf_ap_mean | rf_auc_mean | n_high_correlation_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MU1 | 2963 | 166 | 78 | 0.0263 | 1.0000 | 0.5334 | 2.6162 | 1.0000 | 1.0000 | 11 |
| MU2 | 2348 | 166 | 85 | 0.0362 | 1.0000 | 0.6145 | 2.2106 | 1.0000 | 1.0000 | 12 |
| MU3 | 2260 | 166 | 97 | 0.0429 | 1.0000 | 0.3433 | 4.1726 | 1.0000 | 1.0000 | 11 |

## هم‌پوشانی subsetها
- Jaccard در فایل `subset_overlap_jaccard.csv` و نمودار `plots/subset_overlap.png` آمده است.
- union سطرهای subsetها: **3,060**؛ این union الزاماً یک benchmark مستقل نیست.

## یافته‌های قابل‌اتکا
- کمترین/بیشترین نرخ پرت بین subsetها: **2.63% / 4.29%**.
- میانگین AP جنگل تصادفی با CV و scaling داخل fold: **1.000**؛ این baseline توصیفی است، نه اثبات برتری 3WNCROD.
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
