#!/usr/bin/env python
"""بيدرّب النموذج النهائي (SVM + data augmentation بالضوضاء) على كل الداتا وبيحفظه في models/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib
import numpy as np

from asr import config as C
from asr.audio import add_noise
from asr.data import list_utterances, load_audios
from asr.features import sequence_features, utterance_vector
from asr.models import make_classical

U = list_utterances(); A = load_audios(U); y = np.array([u.label for u in U])
rng = np.random.default_rng(0)
feat = lambda a: utterance_vector(sequence_features(a))
X = [feat(a) for a in A] + [feat(add_noise(a, snr, rng)) for a in A for snr in (20, 10)]
Y = np.concatenate([y, np.repeat(y, 2)])
model = make_classical("SVM (RBF)", probability=True).fit(np.stack(X), Y)
C.MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(model, C.MODEL_PATH)
print("saved", C.MODEL_PATH, "| train samples:", len(Y))
