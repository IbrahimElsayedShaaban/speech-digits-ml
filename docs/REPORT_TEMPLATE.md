# قالب تقرير مادة Speech Recognition

1. **المقدمة**: ما هو الـ ASR، وتطبيقاته، وهدف المشروع.
2. **الداتا سيت**: وصف FSDD (عدد التسجيلات، المتحدثين، الترددات)، وإزاي قسمنا الداتا (LOSO) وليه. حط `results/fig_features.png`.
3. **المنهجية**: خطوات استخراج الـ MFCC (docs/THEORY.md)، النماذج الـ 7، وإعدادات كل نموذج.
4. **النتائج**: جدول `results/results.md` + `fig_models.png` + `fig_confusion_svm.png`.
5. **التحليلات**:
   - ليه الفرق كبير بين random split و speaker-independent؟ (data leakage بين المتحدثين)
   - أثر الـ Δ و ΔΔ (ablation).
   - أثر الضوضاء وفايدة التدريب multi-condition (`fig_noise.png`).
   - أخطاء شائعة في الـ confusion matrix (مثلاً أرقام متقاربة في النطق).
6. **من كلمة معزولة إلى جملة**: الـ segmentation وحساب WER/CER.
7. **الحدود والتطوير**: مفردات محدودة (10 كلمات)، متحدثين قليلين، مقارنة مع Whisper، تجربة CNN/Transformer، داتا عربي.
8. **المراجع**: Rabiner (1989) HMM tutorial، Davis & Mermelstein (1980) MFCC، FSDD.
