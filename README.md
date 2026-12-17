```markdown
# Speech Recognition using Deep Learning (CTC)

A complete speech recognition project built **from scratch** (MFCC feature extraction with NumPy, DTW, GMM-HMM, and ML classifiers) on a real-world dataset, complete with experiments, evaluation benchmarks, a web demo, and a ready-to-use report template.

## Repository Contents
```
data/fsdd/recordings/   Dataset (3,000 WAV recordings) – Free Spoken Digit Dataset
src/asr/                Core library: audio, features (MFCC from scratch), models, metrics, recognizer
scripts/                download_data, train, run_experiments, predict, transcribe_whisper (optional)
app/                    Flask web demo (microphone recording or file upload → text transcription)
tests/                  Pytest unit test suite (7 tests)
results/                Experimental metrics and generated plots
docs/                   THEORY.md (theoretical background) + REPORT_TEMPLATE.md (report template)
models/                 Trained model artifact (svm_digits.joblib)
examples/               Sample audio file for testing the application
```

## Setup & Usage
```bash
pip install -r requirements.txt
python scripts/download_data.py      # If the dataset folder is missing
python scripts/train.py              # Train the final model (~30 seconds)
python scripts/predict.py examples/demo_sequence.wav
python app/server.py                 # Open [http://127.0.0.1:5000](http://127.0.0.1:5000)
python -m pytest -q tests
# Re-run all experiments (~5 minutes):
python scripts/run_experiments.py loso && python scripts/run_experiments.py robust
```
*Note: Browser microphone capture works only over `localhost` or `https`.*

## Dataset
**FSDD (Free Spoken Digit Dataset):** 10 digits (0–9) × 6 speakers × 50 repetitions = **3,000 recordings**, sampled at 8 kHz (see `data/README.md` for full details).

## Experimental Results
Evaluated using **Leave-One-Speaker-Out (LOSO)** cross-validation (trained on 5 speakers, tested on the held-out 6th speaker):

| Model | Accuracy (%) |
|---|---|
| GMM-HMM (6 states) | **82.5 ± 7.6** |
| SVM (RBF) | 79.4 ± 7.3 |
| Random Forest | 77.8 ± 9.9 |
| Logistic Regression | 74.4 ± 7.6 |
| kNN (k=5) | 73.9 ± 11.1 |
| MLP | 73.6 ± 7.7 |
| DTW (40 templates/class) | 69.1 ± 5.3 |

### Key Findings
- **Speaker Leakage vs. Generalization:** Using a **random split** (overlapping speakers across train and test sets) pushes SVM accuracy to **97.3%**, demonstrating that the model memorizes speaker-specific vocal traits (data leakage). Speaker-independent LOSO is the proper evaluation protocol.
- **Dynamic Features:** Adding first-order derivatives ($\Delta$) slightly improves accuracy ($78.5\% \rightarrow 79.6\%$), while second-order derivatives ($\Delta\Delta$) yield no significant gain.
- **Noise Robustness:** A model trained purely on clean audio drops from $79\%$ to $37\%$ accuracy at $\text{SNR} = 0\text{ dB}$, whereas training with noise augmentation recovers accuracy to $60\%$.
- **Connected Digit Sequences:** Evaluated on 360 multi-digit sequences (3–7 digits per utterance via energy-based segmentation followed by classification), the system achieves a Word Error Rate (**WER**) of **19.0%** and a whole-sequence accuracy of **36.9%**. Under $20\text{ dB}$ noise, WER increases to **36.0%**.

Full result tables are available in `results/results.md` and plots in `results/*.png`.

## Limitations & Future Work
- **Vocabulary & Language:** Limited to a 10-word isolated English digit vocabulary across 6 speakers.
- **Segmentation Sensitivity:** Energy-based voice activity detection/segmentation is sensitive to background noise and brief inter-digit pauses.
- **Sequence Demo Behavior:** `examples/demo_sequence.wav` was synthesized from dataset clips; the model may misclassify individual digits (e.g., predicting `8 0 3` for ground truth `8 0 9`), which aligns with the expected ~80% single-digit accuracy.
- **Future Improvements:** Implement CNNs over spectrograms, end-to-end CTC training, Arabic speech datasets (e.g., Mozilla Common Voice), and direct benchmarking against Whisper (`scripts/transcribe_whisper.py`).

## Verification Status
- **Tested:** Core ASR pipeline, all LOSO and noise-robustness experiments, unit tests (`pytest`), and Flask backend API endpoints.
- **Untested:** Live browser microphone capture (`app/static/app.js`) and the optional Whisper transcription script (require an active browser audio session, physical microphone hardware, and external model weights download).

## License
- **Code:** Open for free use and modification.
- **Dataset:** Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (`Jakobovski/free-spoken-digit-dataset`).
