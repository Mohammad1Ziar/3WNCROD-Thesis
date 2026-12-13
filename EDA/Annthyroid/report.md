# جمع‌بندی EDA خانواده Annthyroid

این خانواده شامل 3 subset است: A1, A2, A3.

## جدول مقایسه
| subset | n_samples | n_features | n_outliers | outlier_rate | max_univariate_auc | pc1_variance | effective_dimension | rf_ap_mean | rf_auc_mean | n_high_correlation_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 6355 | 6 | 513 | 0.0807 | 0.9896 | 0.9767 | 1.0480 | 0.9335 | 0.9957 | 0 |
| A2 | 5094 | 6 | 485 | 0.0952 | 0.9894 | 0.9829 | 1.0350 | 0.9339 | 0.9949 | 0 |
| A3 | 4643 | 6 | 303 | 0.0653 | 0.9903 | 0.8777 | 1.2900 | 0.9319 | 0.9965 | 0 |

## هم‌پوشانی subsetها
- Jaccard در فایل `subset_overlap_jaccard.csv` و نمودار `plots/subset_overlap.png` آمده است.
- union سطرهای subsetها: **6,864**؛ این union الزاماً یک benchmark مستقل نیست.

## یافته‌های قابل‌اتکا
- کمترین/بیشترین نرخ پرت بین subsetها: **6.53% / 9.52%**.
- میانگین AP جنگل تصادفی با CV و scaling داخل fold: **0.933**؛ این baseline توصیفی است، نه اثبات برتری 3WNCROD.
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
