from app import mapping as m


def test_split():
    assert m.split_morae("きょうと") == ["きょ", "う", "と"]
    assert m.split_morae("ニホンゴ") == ["に", "ほ", "ん", "ご"]


def test_hl_patterns():
    assert m.hl_from_accent(4, 0) == list("LHHH")
    assert m.hl_from_accent(4, 1) == list("HLLL")
    assert m.hl_from_accent(4, 3) == list("LHHL")
    assert m.hl_from_accent(3, 3) == list("LHH")  # odaka


def test_rule_tones():
    assert m.tone_rule(list("LHH")) == ["T3", "T2", "T1"]
    assert m.tone_rule(list("HLL")) == ["T4", "T3", "T3"]
    assert m.tone_rule(list("LHL")) == ["T3", "T4", "T3"]


def _mk(sts, last_fall=None):
    ms = [{"st": s, "z": (s - sum(sts) / len(sts)) / 0.1, "slope": 0.0, "voiced": 1.0, "start": s, "end": s} for s in sts]
    if last_fall is not None:
        ms[-1].update(start=sts[-1] + last_fall / 2, end=sts[-1] - last_fall / 2)
    return ms


def test_flat_acoustic_is_all_t1():
    flat = _mk([5.0, 5.05, 4.97, 5.02])  # tiny jitter, z-scores are large
    assert m.annotate(flat, "acoustic", 2.0)["tone"] == ["T1"] * 4
    assert m.annotate(flat, "acoustic", 0.5)["tone"] == ["T1"] * 4


def test_non_flat_acoustic_uses_neighbour_change():
    ms = _mk([2.0, 6.0, 6.0])  # L H H
    assert m.annotate(ms, "acoustic", 2.0)["tone"] == ["T3", "T2", "T1"]
    assert m.annotate(_mk([6.0, 2.0, 2.0]), "acoustic", 2.0)["tone"] == ["T4", "T3", "T3"]


def test_last_mora_uses_its_own_fall():
    assert m.annotate(_mk([2.0, 6.0, 6.0]), "acoustic", 2.0)["tone"] == ["T3", "T2", "T1"]
    assert m.annotate(_mk([2.0, 6.0, 6.0], last_fall=3.0), "acoustic", 2.0)["tone"] == ["T3", "T2", "T4"]
    assert m.annotate(_mk([2.0, 6.0, 6.0], last_fall=1.0), "acoustic", 2.0)["tone"] == ["T3", "T2", "T1"]


def test_parse_accent():
    assert m.parse_accent("0", 4)[0] == list("LHHH")
    assert m.parse_accent("3", 4)[0] == list("LHHL")
    assert m.parse_accent("2,3,4", 4)[0] == list("LHHH")
    assert m.parse_accent("2, 3", 4)[0] == list("LHHL")
    assert m.parse_accent("3,4", 4)[1] is not None  # first two morae both L: warning
    import pytest
    for bad in ["5", "-1", "1.5", "a", "2,,3", "2,2", "0,2", ""]:
        with pytest.raises(ValueError):
            m.parse_accent(bad, 4)
