"""مقاييس التقييم: Accuracy، Confusion Matrix، WER، CER."""
import numpy as np


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def confusion(y, p, n=10):
    cm = np.zeros((n, n), dtype=int)
    for a, b in zip(y, p):
        cm[int(a), int(b)] += 1
    return cm


def edit_distance(ref, hyp):
    """Levenshtein على قوائم (كلمات أو حروف)؛ بيرجع (distance, S, D, I)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1
    return int(d[n, m]), int(S), int(D), int(I)


def wer(refs, hyps):
    """Word Error Rate = (S + D + I) / عدد كلمات المرجع، على مستوى الـ corpus."""
    err = sum(edit_distance(r.split(), h.split())[0] for r, h in zip(refs, hyps))
    return err / max(sum(len(r.split()) for r in refs), 1)


def cer(refs, hyps):
    """Character Error Rate."""
    err = sum(edit_distance(list(r.replace(" ", "")), list(h.replace(" ", "")))[0] for r, h in zip(refs, hyps))
    return err / max(sum(len(r.replace(" ", "")) for r in refs), 1)


def plot_confusion(cm, path, title="Confusion Matrix"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set(xlabel="Predicted", ylabel="True", title=title, xticks=range(len(cm)), yticks=range(len(cm)))
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
