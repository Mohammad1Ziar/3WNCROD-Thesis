# جمع‌بندی EDA خانواده German

این خانواده شامل 3 subset است: G1, G2, G3.

## جدول مقایسه
| subset | n_samples | n_features | n_outliers | outlier_rate | max_univariate_auc | pc1_variance | effective_dimension | rf_ap_mean | rf_auc_mean | n_high_correlation_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | 600 | 20 | 9 | 0.0150 | 0.8807 | 0.1942 | 7.9125 | 0.3510 | 0.9306 | 0 |
| G2 | 680 | 20 | 13 | 0.0191 | 0.7699 | 0.1840 | 8.1819 | 0.4578 | 0.9291 | 0 |
| G3 | 594 | 20 | 4 | 0.0067 | 0.8892 | 0.1936 | 7.8767 | 0.2200 | 0.9627 | 0 |

## هم‌پوشانی subsetها
- Jaccard در فایل `subset_overlap_jaccard.csv` و نمودار `plots/subset_overlap.png` آمده است.
- union سطرهای subsetها: **714**؛ این union الزاماً یک benchmark مستقل نیست.

## یافته‌های قابل‌اتکا
- کمترین/بیشترین نرخ پرت بین subsetها: **0.67% / 1.91%**.
- میانگین AP جنگل تصادفی با CV و scaling داخل fold: **0.343**؛ این baseline توصیفی است، نه اثبات برتری 3WNCROD.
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
