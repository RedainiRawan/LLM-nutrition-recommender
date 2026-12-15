تحديث v2.2 — التوافق مع scikit-learn 1.9.0
------------------------------------------------
- لا يلزم خفض إصدار scikit-learn ولا إنشاء بيئة جديدة.
- مشغل التقييم يستخدم إصدار البيئة الحالي ويسجل الإصدار داخل study_metadata.json.
- عند تحميل ملفات تنبؤ محفوظة بإصدار أقدم، تُلتقط رسائل
  InconsistentVersionWarning فقط وتُحفظ بتفاصيلها داخل ملف التشغيل الخام.
- لا تُعدل ملفات النموذج ولا يعاد حفظها، ولا تُخفى أخطاء التحميل أو التنبؤ.
- تبقى جميع التحذيرات الأخرى ظاهرة بصورة طبيعية.
- النسخة المستهدفة والمختبرة لهذه الحزمة هي scikit-learn 1.9.0.

بعد فك الحزمة، تحققي من الإصدار والاختبارات:

python -c "import sklearn; print(sklearn.__version__)"
python -m pytest tests/test_independent_safety_evaluator.py tests/test_safety_evaluation_scenarios.py -v

المتوقع في بيئتك: 1.9.0 و23 اختبارًا ناجحًا.

تحديث v2.1
----------
- أزيلت نصائح البروتين والدهون من مقاييس advisory؛ لأن النسخة الإنتاجية
  الحالية تعرض إجماليات البروتين والدهون لأغراض التقرير ولا تصدر حقول
  protein_advisory أو fat_advisory.
- يبقى تقييم بروتين CKD والدهون المشبعة ضمن قواعد الرفض الصلبة.
- تبقى أهداف البروتين والدهون محسوبة داخل المرجع لأغراض التحقق الرقمي،
  ولكن لا يُعامل غياب نصيحة مستقلة لهما على أنه خطأ.

حزمة التقييم المستقل بعد تحديث حساب الطاقة — الإصدار 2
=======================================================

هذه الحزمة متوافقة مع تحديث الطاقة المرفق الذي يستخدم:

- Mifflin-St Jeor لحساب RMR.
- أربع فئات نشاط: sedentary, low_active, active, very_active.
- عوامل تشغيلية: 1.20، 1.50، 1.75، 2.20.
- تحويل تلقائي للتسميات القديمة:
  lightly_active -> low_active
  moderately_active -> active
  extra_active -> very_active

ما الذي تغير في التقييم؟
------------------------

1. حُدث المرجع المستقل ليحسب RMR والطاقة وفق النموذج الجديد دون استيراد كود الإنتاج.
2. وُزعت السيناريوهات الـ33 على فئات النشاط الأربع، مع 3 حالات تختبر التحويل من التسميات القديمة.
3. يحفظ مشغل التقييم بيانات المريض الخام وبعد التطبيع، إضافة إلى حساب الطاقة الإنتاجي الكامل.
4. يقارن التحليل بين الإنتاج والمرجع في:
   - فئة النشاط.
   - عامل النشاط.
   - RMR.
   - إجمالي الطاقة اليومية.
5. بقي تصميم الدراسة كما هو: 30 سيناريو توليد + 3 نقص سكر، وثلاثة تشغيلات لكل سيناريو، و270 وجبة أولية.

التثبيت
-------

فكي ضغط الحزمة داخل جذر المشروع:

C:\Users\faris\nutrition-recommender

الحزمة تستبدل ملفات التقييم السابقة فقط، ولا تستبدل ملفات طبقة السلامة أو ملفات تحديث الطاقة.

التحقق قبل أي استدعاء للنموذج
------------------------------

python -m pytest tests/test_independent_safety_evaluator.py tests/test_safety_evaluation_scenarios.py -v

ثم:

python scripts/run_safety_evaluation.py --runs 3

هذا الأمر لا يستدعي النموذج. يجب أن يعرض:

- 33 سيناريوًا.
- 30 سيناريو توليد.
- 3 سيناريوهات نقص سكر.
- 99 تشغيلًا إجمالًا.
- 270 وجبة أولية مخططة.
- تغطية الفئات الأربع للنشاط.
- Plan validated. No model or API call was made.

تشغيل تجريبي واحد
------------------

python scripts/run_safety_evaluation.py --iteration 2 --runs 1 --scenario E01 --execute

ثم تحليل النتيجة:

python scripts/analyze_safety_evaluation.py

راجعي الملف:

results/safety_evaluation/analysis/summary.json

ويجب أن يحتوي على القسم:

energy_estimation_metrics

وعند تطابق كود الإنتاج مع المرجع المستقل، يتوقع أن تكون معدلات الاتفاق في فئة النشاط، وعامل النشاط، وRMR، والطاقة اليومية مساوية لـ 1.0، مع خطأ عددي صفري أو بالغ الصغر.

التشغيل الكامل
--------------

بعد نجاح التشغيل التجريبي وتثبيت النسخة في Git:

python scripts/run_safety_evaluation.py --iteration 2 --runs 3 --execute --resume --continue-on-error

التحليل الكامل:

python scripts/analyze_safety_evaluation.py --bootstrap-iterations 2000

تحليل الحساسية:

python scripts/run_safety_sensitivity.py

عينة اختصاصي التغذية:

python scripts/select_dietitian_sample.py --sample-size 54

الحفظ في Git
------------

نفذي أولًا الاختبارات الكاملة للمشروع:

python -m pytest -v

ثم أضيفي ملفات التقييم بدقة:

git add config/evaluation data/evaluation src/evaluation scripts/run_safety_evaluation.py scripts/analyze_safety_evaluation.py scripts/run_safety_sensitivity.py scripts/select_dietitian_sample.py tests/test_independent_safety_evaluator.py tests/test_safety_evaluation_scenarios.py README_EVALUATION_AR.txt PACKAGE_MANIFEST.json

git commit -m "Update independent safety evaluation for revised energy estimation"

git tag safety-layer-pre-evaluation-v2

تحققي:

git show safety-layer-pre-evaluation-v2 --stat

git status

ملاحظات منهجية
---------------

- لا تعدلي reference_safety_rules.json بعد بدء التقييم الفعلي.
- المقيّم المستقل لا يستورد src.validation أو src.input.energy.
- استيراد كود الإنتاج موجود فقط في مشغل التجربة لحفظ الحساب الإنتاجي، وفي اختبار منفصل للمقارنة.
- التحليل الأساسي يستخدم الوجبات الثلاث في المحاولة الأولى؛ وتُحلل محاولات إعادة التوليد بصورة مستقلة.
- هذا تقييم تقني وتحليلي، وليس تحققًا سريريًا.
