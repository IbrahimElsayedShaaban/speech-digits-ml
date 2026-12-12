#!/usr/bin/env python
"""(اختياري) تحويل كلام حر بأي لغة (منها العربي) لنص باستخدام Whisper، وحساب WER لو معاك النص المرجعي.

    pip install openai-whisper
    python scripts/transcribe_whisper.py audio.mp3 --lang ar --ref "النص الصحيح"
ملحوظة: السكريبت ده مش متجرّب في بيئة التطوير (محتاج تنزيل موديل من النت).
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.metrics import cer, wer

ap = argparse.ArgumentParser()
ap.add_argument("audio"); ap.add_argument("--model", default="small"); ap.add_argument("--lang", default=None)
ap.add_argument("--ref", default=None, help="النص المرجعي لحساب WER/CER")
a = ap.parse_args()
import whisper  # noqa: E402
text = whisper.load_model(a.model).transcribe(a.audio, language=a.lang)["text"].strip()
print("النص:", text)
if a.ref:
    print(f"WER = {wer([a.ref], [text]):.1%} | CER = {cer([a.ref], [text]):.1%}")
