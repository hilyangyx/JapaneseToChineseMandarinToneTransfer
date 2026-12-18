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



CHAO = {"T1": ([0, 1], [5, 5]), "T2": ([0, 1], [3, 5]), "T3": ([0, .5, 1], [2, 1, 4]), "T4": ([0, 1], [5, 1])}


def mandarin_syllables(order, dur=0.35, gap=0.25, rng=8.0, sr=P.SR):
    """Isolated syllables with Chao-style contours (1-5 levels over `rng` semitones), separated by pauses."""
    f, a = [], []
    for k, t in enumerate(order):
        x, v = CHAO[t]
        c = 100 * 2 ** (((np.interp(np.linspace(0, 1, int(dur * sr)), x, v) - 1) / 4 * rng) / 12)
        f.append(c), a.append(np.ones(len(c)))
        if k < len(order) - 1:
            f.append(np.full(int(gap * sr), c[-1])), a.append(np.zeros(int(gap * sr)))
    f, a = np.concatenate(f), np.concatenate(a)
    ph = 2 * np.pi * np.cumsum(f) / sr
    return (sum(np.sin(k * ph) / k for k in range(1, 6)) * 0.2 * a).astype(np.float32)


def test_four_mandarin_tones_separated_by_pauses():
    res = P.analyse(mandarin_syllables(["T1", "T2", "T3", "T4"]), 4)
    assert res["segmentation"] == "pauses"
    assert mapping.annotate(res["morae"], "acoustic", 2.0)["tone"] == ["T1", "T2", "T3", "T4"]


def japanese_pattern(hl, ms=130, trans=30, sr=P.SR):
    lv = {"L": 110.0, "H": 165.0}
    f = np.concatenate([np.full(int(ms / 1000 * sr), lv[h]) for h in hl])
    k = int(trans / 1000 * sr) | 1
    f = np.convolve(np.pad(f, k, mode="edge"), np.ones(k) / k, mode="same")[k:-k]  # smooth steps between morae
    ph = 2 * np.pi * np.cumsum(f) / sr
    return (sum(np.sin(j * ph) / j for j in range(1, 6)) * 0.2).astype(np.float32)


def test_continuous_japanese_patterns_still_map_by_relation():
    cases = {"LHHH": ["T3", "T2", "T1", "T1"], "HLLL": ["T4", "T3", "T3", "T3"], "LHHL": ["T3", "T2", "T4", "T3"]}
    for hl, want in cases.items():
        res = P.analyse(japanese_pattern(hl), 4)
        assert mapping.annotate(res["morae"], "acoustic", 2.0)["tone"] == want, hl


def test_model_classifies_pause_separated_tones():
    from app import tone_model
    model = tone_model.load()
    assert model is not None
    res = P.analyse(mandarin_syllables(["T1", "T2", "T3", "T4"]), 4)
    assert mapping.annotate(res["morae"], "acoustic", 2.0, model=model)["tone"] == ["T1", "T2", "T3", "T4"]


def test_model_has_no_flat_override():
    from app import tone_model
    y = synth([(160, 900)])  # perfectly level
    res = P.analyse(y, 3)
    out = mapping.annotate(res["morae"], "acoustic", 2.0, model=tone_model.load())
    assert out["tone"] == ["T1", "T1", "T1"] and all(c is not None for c in out["conf"])
