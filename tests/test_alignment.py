from app import alignment as A, mapping as m


def test_long_vowel_and_geminate_are_split_across_morae():
    ph, pc = A.pronunciation(m.split_morae("がっこう"))
    assert ph == ["ɡ", "a", "kː", "oː"]
    assert pc[1] == [(2, 0, 2)] and pc[2][0] == (2, 1, 2) and pc[3] == [(3, 1, 2)]


def test_edges_split_shared_phones_in_half():
    ph, pc = A.pronunciation(m.split_morae("らーめん"))
    iv = [(0.0, 0.1, "ɾ"), (0.1, 0.3, "aː"), (0.3, 0.4, "m"), (0.4, 0.5, "e"), (0.5, 0.6, "ɴ")]
    assert [round(x, 2) for x in A.edges_from(iv, pc)] == [0.0, 0.2, 0.3, 0.5, 0.6]
