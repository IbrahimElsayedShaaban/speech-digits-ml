"""تحميل Free Spoken Digit Dataset وتقسيمه."""
import re
from dataclasses import dataclass

import numpy as np

from .audio import load_wav
from .config import DATA_DIR

_PAT = re.compile(r"^(\d)_([a-z]+)_(\d+)\.wav$")


@dataclass(frozen=True)
class Utt:
    path: str
    label: int
    speaker: str
    index: int


def list_utterances(root=DATA_DIR):
    out = []
    for p in sorted(root.glob("*.wav")):
        m = _PAT.match(p.name)
        if m:
            out.append(Utt(str(p), int(m[1]), m[2], int(m[3])))
    if not out:
        raise FileNotFoundError(f"مفيش ملفات wav في {root} – شغّل scripts/download_data.py")
    return out


def load_audios(utts):
    return [load_wav(u.path) for u in utts]


def speakers(utts):
    return sorted({u.speaker for u in utts})


def split_speaker_independent(utts, test_speaker):
    tr = [i for i, u in enumerate(utts) if u.speaker != test_speaker]
    te = [i for i, u in enumerate(utts) if u.speaker == test_speaker]
    return np.array(tr), np.array(te)


def split_random(utts, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(utts))
    k = int(len(utts) * test_size)
    return idx[k:], idx[:k]
