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


def test_bad_alignment_is_rejected():
    y = synth([(160, 800)])
    res = P.analyse(y, 3, edges=[0.0, 0.05, 0.10, 0.15])  # covers a sliver of the voiced span
    assert res["aligned"] is False


def test_good_alignment_is_used():
    y = synth([(110, 300), (165, 300), (165, 300)])
    res = P.analyse(y, 3, edges=[0.0, 0.3, 0.6, 0.9])
    assert res["aligned"] is True


def bursts(k, hz=160, on=150, gap=70, sr=P.SR):
    parts = []
    for i in range(k):
        parts.append(synth([(hz, on)], sr))
        if i < k - 1:
            parts.append(synth([(hz, gap)], sr) * 0.03)  # quiet dip between syllables
    return np.concatenate(parts)


def test_nucleus_count_follows_syllables():
    assert [P.count_nuclei(bursts(k)) for k in (1, 2, 3, 4)] == [1, 2, 3, 4]

