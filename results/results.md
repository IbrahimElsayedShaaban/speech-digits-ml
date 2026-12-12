# نتائج التجارب

## 1) Speaker-independent (Leave-One-Speaker-Out)

| Model | Accuracy % (mean ± std) |
|---|---|
| SVM (RBF) | 79.4 ± 7.3 |
| kNN (k=5) | 73.9 ± 11.1 |
| Random Forest | 77.8 ± 9.9 |
| MLP | 73.6 ± 7.7 |
| Logistic Regression | 74.4 ± 7.6 |
| DTW (40 templates/class) | 69.1 ± 5.3 |
| GMM-HMM (6 states) | 82.5 ± 7.6 |

لو قسمنا عشوائيًا (نفس المتحدثين في train و test): SVM = **97.3%**

## 2) أثر الـ features (SVM, LOSO)

| Features | Accuracy % |
|---|---|
| MFCC فقط (13) | 78.5 |
| MFCC + Δ (26) | 79.6 |
| MFCC + Δ + ΔΔ (39) | 79.4 |

## 3) الضوضاء (متوسط LOSO، Accuracy %)

| SNR (dB) | clean | 20 | 15 | 10 | 5 | 0 |
|---|---|---|---|---|---|---|
| clean-trained | 79 | 72 | 68 | 61 | 51 | 37 |
| multi-condition | 81 | 78 | 77 | 74 | 70 | 60 |

## 4) تحويل جمل أرقام كاملة إلى نص (360 جملة)

| Condition | WER % | CER % | Sentence acc % |
|---|---|---|---|
| clean | 19.0 | 19.0 | 36.9 |
| +noise 20 dB | 36.0 | 36.0 | – |
