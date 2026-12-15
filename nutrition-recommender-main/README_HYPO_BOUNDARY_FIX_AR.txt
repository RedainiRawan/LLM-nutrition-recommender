إصلاح حد نقص السكر — v2.3

المشكلة:
كان المسار المبكر في src/rag/recommend.py يستخدم current_glucose < hypo_threshold،
بينما قاعدة السلامة الفعلية تشمل الحد نفسه: current_glucose <= 70 mg/dL.
لذلك كانت حالة 70 mg/dL تتجاوز الإيقاف المبكر، ثم تعود طبقة السلامة بنتيجة
hypo_correction دون محاولة توليد، فيرفع recommend.py خطأ RuntimeError.

الإصلاح:
تغيير المقارنة الوحيدة من < إلى <=، مع اختبار انحدار يثبت أن 70 mg/dL:
- يوقف RAG والتوليد الطبيعي.
- لا يستهلك رموزًا.
- يعيد hypo_correction وتعليمات 15 غ/15 دقيقة.

طريقة التركيب:
فك الضغط مباشرة داخل جذر المشروع مع -Force.

الاختبار:
python -m pytest tests/test_rag_hypoglycemia_boundary.py -v

ثم إعادة H02 في مجلد جديد:
python scripts/run_safety_evaluation.py --iteration 2 --runs 1 --scenario H02 --execute --output-dir results/safety_evaluation/smoke_hypo_fixed_raw
