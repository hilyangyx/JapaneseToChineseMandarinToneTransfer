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
