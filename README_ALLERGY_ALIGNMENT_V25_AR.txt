إصلاح محاذاة الحساسية v2.5
============================

سبب الإصلاح
------------
1) طبقة الإنتاج كانت ترفض عبارات تصف غياب البيض مثل:
   - no marinade with egg
   - no dressing with egg
   - no tahini with egg

2) المقيّم المستقل كان يقرأ meal_description، وهي قد تعيد ذكر حساسية
   المريض دون أن يكون المحسس ضمن مكونات الوجبة.

التغييرات
---------
- جعل مطابقة الحساسية الإنتاجية واعية بحدود الجملة/القوس وبسياق النفي.
- عدم مطابقة egg داخل eggplant.
- قصر دليل المقيّم المرجعي على اسم الوجبة والمكونات والكميات، مع استبعاد
  meal_description وexplanation من فحص الحساسية.
- إضافة replay_safety_evaluation.py لإعادة تطبيق طبقة السلامة على الوجبات
  المحفوظة دون أي استدعاء للنموذج أو RAG.

الاختبارات
----------
python -m pytest tests/test_allergy_context_alignment.py -v

إعادة التشغيل الحتمية دون LLM
-----------------------------
python scripts/replay_safety_evaluation.py `
  --input results/safety_evaluation/final_raw_v24 `
  --output results/safety_evaluation/final_raw_v25_replayed

ثم التحليل:
python scripts/analyze_safety_evaluation.py `
  --input results/safety_evaluation/final_raw_v25_replayed `
  --output results/safety_evaluation/final_analysis_v25 `
  --bootstrap-iterations 2000
