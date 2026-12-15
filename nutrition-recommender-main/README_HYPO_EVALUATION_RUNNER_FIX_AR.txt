إصلاح v2.4 لمسار تقييم نقص السكر

المشكلة:
كان مشغل التقييم يحمّل Embedder وReranker وVector Store قبل بدء أي سيناريو، حتى في حالات نقص السكر التي يجب أن تتوقف قبل RAG والتوليد. إذا انتهت عملية تحميل أحد النماذج بصورة مفاجئة، لا يُكتب ملف completed أو ERROR، فيجد المحلل صفر تشغيلات.

الإصلاح:
- جعل تحميل مكونات Iteration 2 كسولًا.
- حالات current_glucose <= 70 تستدعي المسار الإنتاجي الآمن مباشرة دون تحميل RAG.
- الحالات العادية تحمّل مكونات RAG عند أول حاجة فقط، ثم تعيد استخدامها.
- الإبقاء على إصلاح حد <=70 داخل src/rag/recommend.py.
- إضافة اختبار يمنع تهيئة RAG في حالة H02.

بعد فك الحزمة، شغّل:
python -m pytest tests/test_independent_safety_evaluator.py tests/test_safety_evaluation_scenarios.py tests/test_rag_hypoglycemia_boundary.py tests/test_safety_evaluation_lazy_hypoglycemia.py -v

ثم أعد H02 في مجلد جديد.
