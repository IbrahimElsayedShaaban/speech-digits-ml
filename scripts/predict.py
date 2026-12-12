#!/usr/bin/env python
"""python scripts/predict.py file.wav  → بيطبع النص المتعرَّف عليه."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.audio import load_wav
from asr.recognizer import DigitRecognizer

if len(sys.argv) < 2:
    sys.exit("الاستخدام: python scripts/predict.py file.wav")
r = DigitRecognizer.load().transcribe(load_wav(sys.argv[1]))
print("النص:", r["text"])
for s in r["segments"]:
    print(f"  {s['start']:.2f}-{s['end']:.2f}s  →  {s['digit']}  (ثقة {s['confidence']:.0%})")
