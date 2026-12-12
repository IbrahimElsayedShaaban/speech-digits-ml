from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "fsdd" / "recordings"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "svm_digits.joblib"

SR = 8000                      # sampling rate للداتا سيت
WIN = 200                      # 25 ms
HOP = 80                       # 10 ms
N_FFT = 512                    # zero-padding لدقة ترددية أعلى
N_MELS = 26
N_MFCC = 13
FMIN, FMAX = 0, 4000
PREEMPH = 0.97

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
DIGIT_WORDS_AR = ["صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة"]
