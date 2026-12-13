# اولویت‌بندی ایده‌های بعدی بر اساس EDA

## نکته تفسیری

Random Forest و Logistic در این EDA **supervised** هستند و از برچسب برای آموزش استفاده می‌کنند؛ بنابراین مستقیماً با 3WNCROD که unsupervised است قابل مقایسه نیستند. این مدل‌ها فقط یک **ceiling diagnostic** از ساختار داده‌اند: اگر یک الگوریتم ساده‌ی نظارت‌شده فاصله‌ی زیادی با 3WNCROD داشته باشد، آن subset ظرفیت زیادی برای بهبود دارد؛ اما این فاصله اثبات برتری نیست.

## اولویت 1 — preprocessing و هندسه‌ی فاصله برای داده‌های mixed/categorical

**شواهد:**
- German، Heart، Lymphography، CreditA و Mushroom عمدتاً categorical/ordinal هستند؛ تعداد ویژگی‌های inferred nominal در گزارش هر subset آمده است.
- loader برای nominal codes از فاصله‌ی L2 استفاده می‌کند، درحالی‌که ترتیب codeها لزوماً معنی‌دار نیست.
- قاعده‌ی loader برای MinMax («همه‌ی مقادیر ستون ≤1») نوع ویژگی را از dictionary استخراج نمی‌کند.
- در German، بیشترین تمایز تک‌ویژگی از ستون‌های categorical/ordinal می‌آید؛ G1/G2/G3 هم‌زمان کم‌پرت و از نظر baseline دشوارند.

**ایده‌های پیشنهادی:**
1. نسخه‌ی distance آگاه به نوع: Gower، one-hot + جایگشت feature، یا embedding برای nominal codes.
2. scaling صریح بر اساس data dictionary به‌جای heuristic مقیاس/نوع.
3. مقایسه‌ی controlled: همان λ-search و بودجه، فقط با metric متفاوت.

**اولویت subset:** G1، G2، G3، H1، H2، H3، L1، L2، L3، C1.

## اولویت 2 — search مقاوم و uncertainty برای subsetهای کم‌پرت

**شواهد:**
- 15 subset کمتر از 20 پرت دارند؛ G3 فقط 4 پرت، H3/L1/L2/L3 هرکدام 4 پرت.
- در این subsetها split، seed و threshold بسیار ناپایدارند؛ AP=1 می‌تواند ناشی از تعداد کم پرت یا tie باشد.
- baseline RF در G3 AP=0.220، در G1=0.351 و در MA2=0.271 دارد؛ این‌ها subsetهای مناسب برای سنجش تفاوت واقعی روش‌ها هستند، نه subsetهای مناسب برای جدول‌های پرامتیاز.

**ایده‌های پیشنهادی:**
1. گزارش bootstrap confidence interval برای AP و recall-at-k در سطح row، یا cluster در صورت شناسایی گروه.
2. repeated stratified splits و چند seed؛ انتخاب λ فقط روی train و ارزیابی روی untouched test.
3. معیارهای `AP@prevalence`, `recall@1%`, `precision@top-k` و calibration.
4. nested validation برای feature-wise/Optuna/CMA-ES تا جست‌وجوی λ روی همان داده‌ی گزارش نشود.

**اولویت subset:** G3، H3، L1، L2، L3، C1، G1، G2، W1، W2، W3.

## اولویت 3 — feature-wise search با ساختار redundancy

**شواهد:**
- 9 subset حداقل یک جفت feature با |Spearman ρ|≥0.95 دارند.
- Musk در هر سه subset 11–12 جفت redundant دارد و 166 ویژگی دارد؛ جست‌وجوی مستقل λ برای همه‌ی ویژگی‌ها هزینه را زیاد می‌کند.
- Mushroom/M3 سه جفت redundant دارد و Annthyroid/Thyroid PC1 حدود 0.88–0.98 است؛ این خانواده‌ها عملاً ساختار کم‌بعد دارند.

**ایده‌های پیشنهادی:**
1. cluster کردن featureهای هم‌بسته و اشتراک یک λ در هر cluster.
2. feature selection داخل train fold، سپس جست‌وجوی λ فقط روی featureهای selected.
3. regularized/grouped λ-search برای کاهش جست‌وجوی هم‌پوشان.
4. گزارش runtime بر حسب تعداد featureهای فعال، نه صرفاً زمان کل.

**اولویت subset:** MU1، MU2، MU3، M3، M2، CreditA subsets.

## اولویت 4 — robustness به پرت و scaling

**شواهد:**
- میانه‌ی نرخ flag مبتنی بر IQR در subsetها 2.61% است و بعضی featureها enrichment چند برابری برای کلاس outlier دارند.
- نرخ flag در برخی subsetها و featureها بسیار متفاوت است؛ بنابراین یک preprocessing سراسری برای همه مناسب نیست.
- هیچ outlier حذف نشده و flagها فقط diagnostic باقی مانده‌اند.

**ایده‌های پیشنهادی:**
1. سه مسیر حساسیت: raw/standard scale، robust scale (median/MAD)، و rank/quantile transform.
2. winsorization فقط به‌عنوان preprocessing داخل train fold، همراه با گزارش اثر.
3. سنجش اینکه outlier واقعی با تغییر scaling جابه‌جا می‌شود یا پایدار است؛ outlier flag با label اشتباه نشود.
4. bootstrap over preprocessing pipeline، نه فقط over seed الگوریتم.

**اولویت subset:** Mammography، Annthyroid، Thyroid، German؛ به‌ویژه subsetهایی که flag/enrichment آن‌ها در `outlier_summary.csv` بیشترین است.

## اولویت 5 — جلوگیری از اشباع benchmark و ادعای بیش‌ازحد

**شواهد:**
- RF baseline در M1/M2/M3، MU1/MU2/MU3، W1/W2 به AP=1.0 می‌رسد.
- 3WNCROD نیز در L1/L2/L3، MU1/MU2/MU3 و W1/W2 به AP=1.0 رسیده است.
- در چند subset feature-identical با برچLAB متفاوت وجود دارد؛ در سه subset Mammography یک گروه conflict گزارش شده است. AP=1 می‌تواند محدودیت رتبه‌بندی tie باشد.

**ایده‌های پیشنهادی:**
1. سخت‌تر کردن ارزیابی با perturb/noise، subgroup holdout، یا leave-one-cluster-out.
2. tie-aware metrics و confidence intervals؛ گزارش کردن تعداد نمونه‌های tie.
3. بررسی دستی subsetهای کوچک و تعریف outlierهای موسوم به point anomalies.
4. استفاده از داده‌های سخت‌تر یا stress-test خارج از benchmark برای ادعای generalization.

**اولویت subset:** W1، W2، L1، L2، L3، M1، M2، M3، MU1، MU2، MU3.

## اولویت 6 — اعتبارسنجی در سطح خانواده و کنترل هم‌پوشانی

**شواهد:**
- سه subset هر خانواده ruleهای انتخاب متفاوت دارند و Jaccard آن‌ها در `subset_overlap_jaccard.csv` ثبت شده است.
- prevalence پرت بین subsetهای یک خانواده متفاوت است؛ λ برای هر subset باید per-subset انتخاب شود.
- مجموع 74,041 نمونه subsetها تعداد مستقل نیست.

**ایده‌های پیشنهادی:**
1. گزارش leave-one-subset-out در هر خانواده.
2. ارزیابی مدل/parameter selection روی یک subset و transfer به subsetهای دیگر خانواده.
3. stratification در سطح family هنگام aggregate کردن نتایج، به‌جای micro-average ساده.
4. ثبت rule selector و overlap هر subset در metadata رسمی benchmark.

## اولویت 7 — بازطراحی baseline مقایسه

**شواهد:**
- RF AP در A3=0.932 در برابر AP ثبت‌شده‌ی reproduction برابر 0.278 است؛ A1/A2 نیز gap بزرگی دارند.
- MA1 gap حدود 0.30 و MA3 حدود 0.26 دارد.
- این gaps نشان می‌دهند ساختار داده بسیار قابل یادگیری است، ولی چون RF supervised است نمی‌توان آن را مزیت 3WNCROD دانست.

**ایده‌های پیشنهادی:**
1. یک baseline unsupervised هم‌بودجه: IsolationForest، kNN distance، LOF، PCA reconstruction error، ECOD و One-Class SVM.
2. یک baseline supervised با budget برابر: feature-wise λ search با همان preprocessing/split.
3. گزارش هم‌زمان AP، AUC، runtime و تعداد featureهای فعال.
4. تعریف از پیش «برد»/«باخت» و tie policy پیش از اجرای نهایی.

## جمع‌بندی پیشنهادی ترتیب اجرا

1. **اول:** distance/preprocessing صریح و type-aware برای German/Heart/Lymphography/CreditA.
2. **دوم:** protocol مطمئن برای subsetهای کم‌پرت: repeated/nested validation و uncertainty.
3. **سوم:** grouped feature-wise λ-search برای Musk و featureهای redundant.
4. **چهارم:** robustness pipeline برای scaling/outlierها.
5. **پنجم:** stress-test برای subsetهای اشباع‌شده و بررسی tie/conflicting labels.
6. **ششم:** leave-one-subset-out و family-aware aggregation.

این ترتیب بیشترین احتمال را برای تولید improvement قابل‌دفاع دارد، چون ابتدا محدودیت‌های اندازه‌گیری و اعتبار را کم می‌کند و سپس هزینه‌ی جست‌وجو را روی ساختار واقعی داده بهینه می‌کند.
