# مشروع Speech Recognition – تحويل الكلام إلى نص

مشروع كامل لمادة التعرف على الكلام، مبني **من الصفر** (استخراج MFCC بـ numpy، وDTW، وGMM-HMM، ونماذج ML) على داتا سيت حقيقية، ومعاه تجارب وتقييم وتطبيق ويب وتقرير جاهز.

## المحتويات
```
data/fsdd/recordings/   الداتا سيت (3000 تسجيل WAV) – Free Spoken Digit Dataset
src/asr/                الكود الأساسي: audio, features (MFCC من الصفر), models, metrics, recognizer
scripts/                download_data, train, run_experiments, predict, transcribe_whisper (اختياري)
app/                    Flask web demo (تسجيل بالميكروفون أو رفع ملف → النص)
tests/                  اختبارات pytest (7 اختبارات)
results/                النتائج والرسومات اللي طلعت من التجارب
docs/                   THEORY.md (شرح نظري) + REPORT_TEMPLATE.md (قالب التقرير)
models/                 الموديل المدرَّب (svm_digits.joblib)
examples/               ملف صوتي تجريبي لتجربة التطبيق
```

## التشغيل
```bash
pip install -r requirements.txt
python scripts/download_data.py      # لو فولدر الداتا ناقص
python scripts/train.py              # تدريب الموديل النهائي (~30 ثانية)
python scripts/predict.py examples/demo_sequence.wav
python app/server.py                 # افتح http://127.0.0.1:5000
python -m pytest -q tests
# إعادة كل التجارب (حوالي 5 دقايق):
python scripts/run_experiments.py loso && python scripts/run_experiments.py robust
```
الميكروفون في المتصفح بيشتغل بس على `localhost` أو `https`.

## الداتا سيت
FSDD: 10 أرقام (0–9) × 6 متحدثين × 50 تكرار = **3000 تسجيل**، تردد 8 kHz (التفاصيل في `data/README.md`).

## النتائج الفعلية
التقييم **Leave-One-Speaker-Out** (تدريب على 5 متحدثين واختبار على السادس):

| Model | Accuracy % |
|---|---|
| GMM-HMM (6 states) | **82.5 ± 7.6** |
| SVM (RBF) | 79.4 ± 7.3 |
| Random Forest | 77.8 ± 9.9 |
| Logistic Regression | 74.4 ± 7.6 |
| kNN (k=5) | 73.9 ± 11.1 |
| MLP | 73.6 ± 7.7 |
| DTW (40 templates/class) | 69.1 ± 5.3 |

ملاحظات مهمة للتقرير:
- لو قسمنا الداتا **عشوائيًا** (نفس المتحدثين في train و test) الـ SVM بيوصل **97.3%**؛ يعني الفرق الكبير سببه إن النموذج بيتعلّم المتحدث نفسه (data leakage). التقييم الصح هو speaker-independent.
- الـ Δ بتزوّد الدقة شوية (78.5 ← 79.6)، والـ ΔΔ مش بتفرق.
- **الضوضاء**: الموديل المتدرّب على صوت نضيف بينزل من 79% إلى 37% عند SNR = 0 dB، والتدريب بـ noise augmentation بيرفعه لـ 60%.
- **جملة أرقام كاملة** (360 جملة، 3–7 أرقام، segmentation ثم تصنيف): WER = **19.0%**، ودقة الجملة كلها 36.9%. مع ضوضاء 20 dB الـ WER بيبقى 36.0%.

الجداول الكاملة في `results/results.md` والرسومات في `results/*.png`.

## حدود المشروع (اكتبها بصراحة في التقرير)
- المفردات 10 كلمات بس، والمتحدثين 6، وفي الإنجليزي.
- الـ segmentation بيعتمد على طاقة الصوت، فبيتأثر بالضوضاء العالية وبالوقفات القصيرة بين الأرقام.
- ملف `examples/demo_sequence.wav` اتولّد من تسجيلات الداتا سيت، والموديل مش بيصيب كل الأرقام فيه (مثلاً بيقرأه `8 0 3` والمرجع `8 0 9`)، وده متوقع من دقة ~80%.
- ممكن تطوّر: CNN على الـ spectrogram، أو CTC، أو داتا عربي من Common Voice، ومقارنة مع Whisper (`scripts/transcribe_whisper.py`).

## ما اتجرّب وما لم يتجرّب
اتجرّب فعليًا: الكود كله، والتجارب، والاختبارات، وواجهة الـ API (باختبار Flask). **ما اتجرّبش**: التسجيل بالميكروفون من المتصفح (`app/static/app.js`) وسكريبت Whisper، لأنهم محتاجين متصفح وميكروفون وتنزيل موديل.

## الترخيص
الكود: استخدمه في مشروعك بحرية. الداتا سيت: CC BY-SA 4.0 (Jakobovski/free-spoken-digit-dataset).
