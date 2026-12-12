#!/usr/bin/env python
"""بيشغّل كل التجارب ويطلّع النتائج والرسومات في results/."""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from asr import config as C
from asr.audio import add_noise, build_sequence
from asr.data import list_utterances, load_audios, speakers, split_random, split_speaker_independent
from asr.features import log_mel_spectrogram, mfcc, sequence_features, utterance_vector
from asr.metrics import accuracy, cer, confusion, plot_confusion, wer
from asr.models import CLASSICAL, DTWClassifier, HMMClassifier, make_classical
from asr.recognizer import DigitRecognizer

C.RESULTS_DIR.mkdir(exist_ok=True)
STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"   # all | loso | robust
RJ = C.RESULTS_DIR / "results.json"
R, T0 = (json.load(open(RJ)) if RJ.exists() and STAGE != "all" else {}), time.time()
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)

U = list_utterances(); A = load_audios(U); y = np.array([u.label for u in U]); spk = np.array([u.speaker for u in U])
S = [sequence_features(a) for a in A]
V = np.stack([utterance_vector(s) for s in S])
SPK = speakers(U)
R["dataset"] = {"utterances": len(U), "speakers": SPK, "classes": 10, "sr": C.SR,
                "mean_frames": float(np.mean([len(s) for s in S]))}
log("features", V.shape)

if STAGE in ("all", "loso"):
    # ---------- شكل الـ pipeline ----------
    x = A[0]
    fig, ax = plt.subplots(3, 1, figsize=(7, 6))
    ax[0].plot(np.arange(len(x)) / C.SR, x, lw=.6); ax[0].set(title=f"Waveform (digit {y[0]})", xlabel="sec")
    ax[1].imshow(log_mel_spectrogram(x).T, origin="lower", aspect="auto", cmap="magma"); ax[1].set(title="Log-Mel spectrogram", ylabel="mel bin")
    ax[2].imshow(mfcc(x).T, origin="lower", aspect="auto", cmap="coolwarm"); ax[2].set(title="MFCC (13)", xlabel="frame")
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / "fig_features.png", dpi=140); plt.close(fig)

    # ---------- 1) Speaker-independent (Leave-One-Speaker-Out) ----------
    loso, per_spk, conf_svm = {}, {}, np.zeros((10, 10), int)
    def run(name, fit_predict):
        accs = []
        for s in SPK:
            tr, te = split_speaker_independent(U, s)
            p = fit_predict(tr, te)
            accs.append(accuracy(y[te], p)); per_spk.setdefault(name, {})[s] = accs[-1]
            if name == "SVM (RBF)":
                conf_svm[:] += confusion(y[te], p)
        loso[name] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
        log(f"LOSO {name}: {loso[name]['mean']:.3f} ± {loso[name]['std']:.3f}")

    for n in CLASSICAL:
        run(n, lambda tr, te, n=n: make_classical(n).fit(V[tr], y[tr]).predict(V[te]))
    run("DTW (40 templates/class)", lambda tr, te: DTWClassifier(40).fit([S[i] for i in tr], y[tr]).predict([S[i] for i in te]))
    run("GMM-HMM (6 states)", lambda tr, te: HMMClassifier(6).fit([S[i] for i in tr], y[tr]).predict([S[i] for i in te]))
    R["loso"], R["per_speaker"] = loso, per_spk
    plot_confusion(conf_svm, C.RESULTS_DIR / "fig_confusion_svm.png", "SVM – LOSO (aggregated)")
    R["svm_confusion"] = conf_svm.tolist()

    names = list(loso)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(names, [loso[n]["mean"] * 100 for n in names], xerr=[loso[n]["std"] * 100 for n in names], color="#0b6b57")
    ax.set(xlabel="Accuracy % (leave-one-speaker-out)", xlim=(40, 100)); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / "fig_models.png", dpi=140); plt.close(fig)

    # ---------- 2) Speaker-dependent (random split) مقارنةً بالـ independent ----------
    tr, te = split_random(U, 0.2)
    R["random_split_svm"] = accuracy(y[te], make_classical("SVM (RBF)").fit(V[tr], y[tr]).predict(V[te]))
    log("random split SVM", R["random_split_svm"])

    # ---------- 3) Ablation على الـ features (SVM, LOSO) ----------
    abl = {}
    for name, cols in {"MFCC فقط (13)": 13, "MFCC + Δ (26)": 26, "MFCC + Δ + ΔΔ (39)": 39}.items():
        Vx = np.stack([utterance_vector(s[:, :cols], cols=min(cols, 26)) for s in S]); a = []
        for s in SPK:
            tr, te = split_speaker_independent(U, s)
            a.append(accuracy(y[te], make_classical("SVM (RBF)").fit(Vx[tr], y[tr]).predict(Vx[te])))
        abl[name] = float(np.mean(a))
    R["ablation_features"] = abl; log("ablation", abl)

if STAGE in ("all", "robust"):
    # ---------- 4+5) الضوضاء + جملة كاملة (LOSO على كل المتحدثين) ----------
    feat = lambda a: utterance_vector(sequence_features(a))
    snrs = ["clean", 20, 15, 10, 5, 0]
    noise = {"clean-trained": np.zeros(len(snrs)), "multi-condition": np.zeros(len(snrs))}
    sq = {k: [] for k in ("refs", "hyps", "hyps_n")}
    rng = np.random.default_rng(0)
    for s in SPK:
        tr, te = split_speaker_independent(U, s)
        Va = np.stack([feat(add_noise(A[i], snr, rng)) for i in tr for snr in (20, 10)])
        m_clean = make_classical("SVM (RBF)").fit(V[tr], y[tr])
        m_multi = make_classical("SVM (RBF)").fit(np.vstack([V[tr], Va]), np.concatenate([y[tr], np.repeat(y[tr], 2)]))
        for k, snr in enumerate(snrs):
            Vt = np.stack([feat(A[i] if snr == "clean" else add_noise(A[i], snr, rng)) for i in te])
            noise["clean-trained"][k] += accuracy(y[te], m_clean.predict(Vt)) / len(SPK)
            noise["multi-condition"][k] += accuracy(y[te], m_multi.predict(Vt)) / len(SPK)
        rec = DigitRecognizer(m_multi); by = {d: [i for i in te if y[i] == d] for d in range(10)}
        for n in range(60):
            digits = rng.integers(0, 10, rng.integers(3, 8)).tolist()
            audio = build_sequence([A[rng.choice(by[d])] for d in digits], rng=rng)
            sq["refs"].append(" ".join(map(str, digits)))
            sq["hyps"].append(rec.transcribe(audio)["text"])
            sq["hyps_n"].append(rec.transcribe(add_noise(audio, 20, rng))["text"])
            if s == SPK[0] and n == 0:
                sf.write(C.ROOT / "examples" / "demo_sequence.wav", audio, C.SR)
                (C.ROOT / "examples" / "demo_sequence.txt").write_text(sq["refs"][0] + "\n")
        log("speaker done:", s)
    noise = {k: v.tolist() for k, v in noise.items()}
    R["noise"] = {"snr": [str(x) for x in snrs], **noise}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, v in noise.items():
        ax.plot([str(x) for x in snrs], np.array(v) * 100, marker="o", label=k)
    ax.set(xlabel="SNR (dB)", ylabel="Accuracy %", title="Noise robustness (LOSO average)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / "fig_noise.png", dpi=140); plt.close(fig)
    r_, h_, hn_ = sq["refs"], sq["hyps"], sq["hyps_n"]
    R["sequence"] = {"n": len(r_), "WER": wer(r_, h_), "CER": cer(r_, h_), "sentence_acc": float(np.mean([a == b for a, b in zip(r_, h_)])),
                     "WER_20dB": wer(r_, hn_), "CER_20dB": cer(r_, hn_)}
    log("noise", noise); log("sequence", R["sequence"])

# ---------- حفظ ----------
json.dump(R, open(RJ, "w"), ensure_ascii=False, indent=2)
if "loso" in R and "sequence" in R:
    L = ["# نتائج التجارب\n", "## 1) Speaker-independent (Leave-One-Speaker-Out)\n", "| Model | Accuracy % (mean ± std) |", "|---|---|"]
    L += [f"| {n} | {v['mean']*100:.1f} ± {v['std']*100:.1f} |" for n, v in R["loso"].items()]
    L += [f"\nلو قسمنا عشوائيًا (نفس المتحدثين في train و test): SVM = **{R['random_split_svm']*100:.1f}%**\n",
          "## 2) أثر الـ features (SVM, LOSO)\n", "| Features | Accuracy % |", "|---|---|"]
    L += [f"| {k} | {v*100:.1f} |" for k, v in R["ablation_features"].items()]
    nz = R["noise"]; L += ["\n## 3) الضوضاء (متوسط LOSO، Accuracy %)\n", "| SNR (dB) | " + " | ".join(nz["snr"]) + " |", "|---|" + "---|" * len(nz["snr"])]
    L += [f"| {k} | " + " | ".join(f"{x*100:.0f}" for x in nz[k]) + " |" for k in ("clean-trained", "multi-condition")]
    q = R["sequence"]
    L += [f"\n## 4) تحويل جمل أرقام كاملة إلى نص ({q['n']} جملة)\n", "| Condition | WER % | CER % | Sentence acc % |", "|---|---|---|---|",
          f"| clean | {q['WER']*100:.1f} | {q['CER']*100:.1f} | {q['sentence_acc']*100:.1f} |", f"| +noise 20 dB | {q['WER_20dB']*100:.1f} | {q['CER_20dB']*100:.1f} | – |"]
    (C.RESULTS_DIR / "results.md").write_text("\n".join(L) + "\n", encoding="utf8")
log("saved results/")
