import numpy as np
import pytest
from asr.config import DATA_DIR
from asr.data import list_utterances, load_audios, split_random
from asr.features import sequence_features, utterance_vector
from asr.metrics import accuracy
from asr.models import make_classical

pytestmark = pytest.mark.skipif(not DATA_DIR.exists(), reason="الداتا مش موجودة")


def test_svm_learns_digits_on_subset():
    U = list_utterances()[::3]
    A = load_audios(U)
    V = np.stack([utterance_vector(sequence_features(a)) for a in A])
    y = np.array([u.label for u in U])
    tr, te = split_random(U, 0.25)
    assert accuracy(y[te], make_classical("SVM (RBF)").fit(V[tr], y[tr]).predict(V[te])) > 0.85
