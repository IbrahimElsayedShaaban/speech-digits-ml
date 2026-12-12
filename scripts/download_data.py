#!/usr/bin/env python
"""بينزل Free Spoken Digit Dataset من GitHub (لو مش موجود عندك)."""
import io, shutil, sys, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "fsdd" / "recordings"
URL = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/heads/master"

if DEST.exists() and any(DEST.glob("*.wav")):
    print(f"الداتا موجودة بالفعل في {DEST}"); sys.exit(0)
print("جاري التنزيل (~16MB)...")
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
DEST.mkdir(parents=True, exist_ok=True)
for n in z.namelist():
    if "/recordings/" in n and n.endswith(".wav"):
        (DEST / Path(n).name).write_bytes(z.read(n))
print("تمام:", len(list(DEST.glob('*.wav'))), "ملف")
