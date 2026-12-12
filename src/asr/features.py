"""استخراج MFCC من الصفر باستخدام numpy فقط (عشان نفهم كل خطوة)."""
import numpy as np
from scipy.fft import dct

from .audio import trim_silence
from .config import FMAX, FMIN, HOP, N_FFT, N_MELS, N_MFCC, PREEMPH, SR, WIN


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX):
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        fb[i - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[i - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb


_FB = mel_filterbank()


def frame_signal(x, win=WIN, hop=HOP):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def log_mel_spectrogram(x):
    x = np.append(x[0], x[1:] - PREEMPH * x[:-1])          # 1) pre-emphasis
    fr = frame_signal(x) * np.hamming(WIN)                  # 2) framing + windowing
    power = np.abs(np.fft.rfft(fr, n=N_FFT)) ** 2 / N_FFT   # 3) power spectrum
    return np.log(power @ _FB.T + 1e-10)                    # 4) mel filterbank + log


def mfcc(x, n_mfcc=N_MFCC):
    return dct(log_mel_spectrogram(x), type=2, axis=1, norm="ortho")[:, :n_mfcc]  # 5) DCT


def delta(f, N=2):
    T = len(f)
    pad = np.pad(f, ((N, N), (0, 0)), mode="edge")
    den = 2 * sum(n * n for n in range(1, N + 1))
    return sum(n * (pad[N + n:N + n + T] - pad[N - n:N - n + T]) for n in range(1, N + 1)) / den


def cmvn(f):
    return (f - f.mean(axis=0)) / (f.std(axis=0) + 1e-8)


def sequence_features(x, trim=True):
    """(T, 39): MFCC + delta + delta-delta مع CMVN."""
    if trim:
        x = trim_silence(x)
    c = mfcc(x)
    d = delta(c)
    return cmvn(np.hstack([c, d, delta(d)]))


def utterance_vector(seq, parts=8, cols=26):
    """متجه ثابت الطول (286) من تسلسل MFCC: mean/std + متوسطات زمنية لـ 8 أجزاء."""
    if len(seq) < parts:
        seq = np.pad(seq, ((0, parts - len(seq)), (0, 0)), mode="edge")
    chunks = [c[:, :cols].mean(axis=0) for c in np.array_split(seq, parts)]
    return np.concatenate([seq.mean(axis=0), seq.std(axis=0), *chunks])
