"""Web demo: ارفع/سجّل صوت أرقام → النص. التشغيل: python app/server.py"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import soundfile as sf
from flask import Flask, jsonify, render_template, request

from asr.audio import normalize, to_mono_sr
from asr.config import MODEL_PATH, SR
from asr.recognizer import DigitRecognizer

HERE = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
_rec = None


def recognizer():
    global _rec
    if _rec is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("الموديل مش موجود – شغّل: python scripts/train.py")
        _rec = DigitRecognizer.load()
    return _rec


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/transcribe")
def transcribe():
    f = request.files.get("audio")
    data = f.read() if f else request.get_data()
    if not data:
        return jsonify(error="مفيش صوت مرفوع"), 400
    try:
        x, fs = sf.read(io.BytesIO(data), dtype="float32")
    except Exception:
        return jsonify(error="الملف لازم يكون WAV"), 400
    x = normalize(to_mono_sr(x, fs, SR))
    if len(x) < SR * 0.1:
        return jsonify(error="التسجيل قصير جدًا"), 400
    out = recognizer().transcribe(x)
    bins = np.array_split(np.abs(x), 200)
    out["peaks"] = [float(b.max()) if len(b) else 0.0 for b in bins]
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
