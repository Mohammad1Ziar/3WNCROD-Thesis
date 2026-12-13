# جمع‌بندی EDA خانواده Mushroom

این خانواده شامل 3 subset است: M1, M2, M3.

## جدول مقایسه
| subset | n_samples | n_features | n_outliers | outlier_rate | max_univariate_auc | pc1_variance | effective_dimension | rf_ap_mean | rf_auc_mean | n_high_correlation_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 1649 | 22 | 193 | 0.1170 | 0.9793 | 0.3065 | 5.5720 | 1.0000 | 1.0000 | 0 |
| M2 | 3218 | 22 | 210 | 0.0653 | 0.9599 | 0.4581 | 3.5938 | 1.0000 | 1.0000 | 1 |
| M3 | 1211 | 22 | 11 | 0.0091 | 1.0000 | 0.3023 | 5.6943 | 1.0000 | 1.0000 | 3 |

## هم‌پوشانی subsetها
- Jaccard در فایل `subset_overlap_jaccard.csv` و نمودار `plots/subset_overlap.png` آمده است.
- union سطرهای subsetها: **4,429**؛ این union الزاماً یک benchmark مستقل نیست.

## یافته‌های قابل‌اتکا
- کمترین/بیشترین نرخ پرت بین subsetها: **0.91% / 11.70%**.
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
