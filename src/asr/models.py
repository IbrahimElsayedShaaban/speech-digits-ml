"""نماذج التعرف: DTW (template matching)، GMM-HMM لكل كلمة، ونماذج scikit-learn."""
import warnings

import numpy as np
from librosa.sequence import dtw
from scipy.spatial.distance import cdist
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_classical(name, probability=False, seed=0):
    """نماذج بتشتغل على متجه ثابت الطول (utterance_vector)."""
    clf = {
        "SVM (RBF)": (CalibratedClassifierCV(SVC(C=10, gamma="scale", random_state=seed), cv=3, ensemble=False)
                      if probability else SVC(C=10, gamma="scale", random_state=seed)),
        "kNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=2000),
    }[name]
    return make_pipeline(StandardScaler(), clf)


CLASSICAL = ["SVM (RBF)", "kNN (k=5)", "Random Forest", "MLP", "Logistic Regression"]


class DTWClassifier:
    """Dynamic Time Warping: بيقارن التسجيل بقوالب (templates) من كل كلمة."""

    def __init__(self, templates_per_class=30, seed=0):
        self.k, self.seed = templates_per_class, seed

    def fit(self, seqs, y):
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.templates_ = {}
        for c in self.classes_:
            idx = rng.permutation(np.where(y == c)[0])[: self.k]
            self.templates_[c] = [seqs[i] for i in idx]
        return self

    @staticmethod
    def distance(a, b):
        D = dtw(C=cdist(a, b, "euclidean"), backtrack=False)
        return D[-1, -1] / (len(a) + len(b))

    def predict(self, seqs):
        preds = []
        for s in seqs:
            scores = [min(self.distance(s, t) for t in self.templates_[c]) for c in self.classes_]
            preds.append(self.classes_[int(np.argmin(scores))])
        return np.array(preds)


class HMMClassifier:
    """GMM-HMM left-to-right لكل كلمة؛ التصنيف بأعلى log-likelihood."""

    def __init__(self, n_states=6, n_mix=1, n_iter=15, seed=0):
        self.n_states, self.n_mix, self.n_iter, self.seed = n_states, n_mix, n_iter, seed

    def _new(self):
        from hmmlearn.hmm import GMMHMM, GaussianHMM
        n = self.n_states
        if self.n_mix > 1:
            m = GMMHMM(n, n_mix=self.n_mix, covariance_type="diag", n_iter=self.n_iter,
                       init_params="mcw", params="stmcw", random_state=self.seed, min_covar=1e-2)
        else:
            m = GaussianHMM(n, covariance_type="diag", n_iter=self.n_iter, init_params="mc",
                            params="stmc", random_state=self.seed, min_covar=1e-2)
        m.startprob_ = np.eye(n)[0]
        T = np.zeros((n, n))
        for i in range(n):
            T[i, i] = 0.6
            T[i, min(i + 1, n - 1)] += 0.4
        m.transmat_ = T
        return m

    def fit(self, seqs, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for c in self.classes_:
                data = [seqs[i] for i in np.where(y == c)[0]]
                m = self._new()
                m.fit(np.vstack(data), [len(d) for d in data])
                self.models_[c] = m
        return self

    def predict(self, seqs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            S = np.array([[self.models_[c].score(s) for c in self.classes_] for s in seqs])
        return self.classes_[S.argmax(axis=1)]
