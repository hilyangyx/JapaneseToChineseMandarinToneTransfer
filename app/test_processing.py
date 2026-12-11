import numpy as np
from app import mapping, processing as P


def synth(freqs_ms, sr=P.SR):
    f = np.concatenate([np.full(int(ms / 1000 * sr), hz, float) for hz, ms in freqs_ms])
    ph = 2 * np.pi * np.cumsum(f) / sr
    return (sum(np.sin(k * ph) / k for k in range(1, 6)) * 0.2).astype(np.float32)


def tones(y, n, method="acoustic"):
    return mapping.annotate(P.analyse(y, n)["morae"], method, 2.0)["tone"]


def test_flat_word_with_edge_glitches_is_all_t1():
    y = synth([(210, 40), (160, 900), (118, 40)])  # flat body, jittery first/last 40 ms
    assert tones(y, 3) == ["T1"] * 3
    assert tones(y, 4) == ["T1"] * 4


def test_real_contour_survives_trimming():
    y = synth([(110, 400), (165, 400), (165, 400)])  # L H H
    assert tones(y, 3, "rule") == ["T3", "T2", "T1"]
