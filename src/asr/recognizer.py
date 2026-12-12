"""من ملف صوت كامل إلى نص: segmentation ثم تصنيف كل جزء."""
import joblib
import numpy as np

from .audio import segment_speech
from .config import MODEL_PATH, SR
from .features import sequence_features, utterance_vector


class DigitRecognizer:
    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(joblib.load(path))

    def classify(self, x):
        v = utterance_vector(sequence_features(x))[None]
        if hasattr(self.model, "predict_proba"):
            p = self.model.predict_proba(v)[0]
            i = int(p.argmax())
            return int(self.model.classes_[i]), float(p[i])
        return int(self.model.predict(v)[0]), None

    def transcribe(self, x, sr=SR):
        segs = []
        for s, e in segment_speech(x, sr):
            digit, conf = self.classify(x[s:e])
            segs.append({"start": s / sr, "end": e / sr, "digit": digit, "confidence": conf})
        return {"text": " ".join(str(s["digit"]) for s in segs), "segments": segs, "duration": len(x) / sr}
