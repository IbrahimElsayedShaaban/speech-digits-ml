"""تحميل الصوت، تطبيعه، قص الصمت، وتقسيم الكلام (VAD بسيط بالطاقة)."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .config import HOP, SR, WIN


def normalize(x, peak=0.95):
    m = np.max(np.abs(x)) if len(x) else 0
    return (x / m * peak).astype(np.float32) if m > 0 else x.astype(np.float32)


def to_mono_sr(x, fs, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs != sr:
        g = gcd(int(fs), int(sr))
        x = resample_poly(x, sr // g, fs // g).astype(np.float32)
    return x


def load_wav(path, sr=SR):
    x, fs = sf.read(path, dtype="float32")
    return normalize(to_mono_sr(x, fs, sr))


def frame_db(x, win=WIN, hop=HOP):
    """طاقة كل frame بالـ dB نسبةً لأعلى frame."""
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1))
    return 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)


def trim_silence(x, thr_db=-35, margin=3):
    db = frame_db(x)
    act = np.where(db > thr_db)[0]
    if len(act) == 0:
        return x
    a = max(act[0] - margin, 0) * HOP
    b = min(act[-1] + margin + 1, len(db)) * HOP + WIN
    return x[a:b]


def segment_speech(x, sr=SR, thr_db=-30, min_dur=0.10, min_gap=0.22, pad=0.04):
    """بيرجع قائمة (start, end) بالعينات لكل جزء كلام منفصل."""
    db = frame_db(x)
    act = db > thr_db
    runs, start = [], None
    for i, a in enumerate(act):
        if a and start is None:
            start = i
        if not a and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, len(act)])
    gap = int(min_gap * sr / HOP)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out = []
    for a, b in merged:
        if (b - a) * HOP / sr < min_dur:
            continue
        s = max(int((a * HOP) - pad * sr), 0)
        e = min(int(b * HOP + WIN + pad * sr), len(x))
        out.append((s, e))
    return out


def add_noise(x, snr_db, rng=None):
    rng = rng or np.random.default_rng(0)
    p = np.mean(x ** 2) + 1e-12
    noise = rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))
    return (x + noise).astype(np.float32)


def build_sequence(chunks, sr=SR, gap=(0.35, 0.7), lead=0.3, rng=None):
    """بيلزق عدة تسجيلات في ملف واحد بينهم صمت (لتجربة التعرف على جملة كاملة)."""
    rng = rng or np.random.default_rng(0)
    sil = lambda sec: (rng.standard_normal(int(sec * sr)) * 1e-4).astype(np.float32)
    parts = [sil(lead)]
    for c in chunks:
        parts += [normalize(c), sil(rng.uniform(*gap))]
    return np.concatenate(parts)
