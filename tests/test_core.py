import numpy as np
from asr.audio import build_sequence, segment_speech
from asr.features import delta, mel_filterbank, mfcc, sequence_features, utterance_vector
from asr.metrics import cer, edit_distance, wer


def tone(sec=0.4, f=300, sr=8000):
    t = np.arange(int(sec * sr)) / sr
    return (0.8 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_filterbank_shape_and_nonempty():
    fb = mel_filterbank()
    assert fb.shape == (26, 257) and (fb.sum(axis=1) > 0).all()


def test_feature_shapes():
    x = tone()
    assert mfcc(x).shape[1] == 13
    seq = sequence_features(x)
    assert seq.shape[1] == 39 and utterance_vector(seq).shape == (286,)


def test_delta_of_ramp_is_constant():
    ramp = np.arange(20, dtype=float)[:, None]
    assert np.allclose(delta(ramp)[3:-3], 1.0)


def test_wer_known_example():
    assert edit_distance("a b c".split(), "a x c d".split())[0] == 2
    assert abs(wer(["a b c"], ["a x c d"]) - 2 / 3) < 1e-9
    assert cer(["1 2 3"], ["1 2 3"]) == 0


def test_segmentation_finds_all_words():
    x = build_sequence([tone(), tone(f=500), tone(f=700)], rng=np.random.default_rng(0))
    assert len(segment_speech(x)) == 3
