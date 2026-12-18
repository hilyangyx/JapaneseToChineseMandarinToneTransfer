import numpy as np
from scripts import train_aishell3 as T
from scripts.synth_tones import make_sequence


def test_parse_content_line():
    u, ch, tn = T.parse_content_line("SSB00050001.wav\t广 guang3 州 zhou1 女 nv3 大 da4")
    assert (u, ch, tn) == ("SSB00050001", ["广", "州", "女", "大"], [3, 1, 3, 4])
    assert T.speaker_of(u) == "SSB0005"
    assert T.parse_content_line("SSB00050002.wav\t广 guang3 州") is None  # count mismatch is skipped


def test_utterance_features_pairs_syllables_with_tones():
    rng = np.random.default_rng(5)
    y, tones, edges, _ = make_sequence(rng, k=4, continuous=False)
    words = [(edges[i], edges[i + 1]) for i in range(4)]
    X, lab = T.utterance_features(y, words, [int(t) + 1 for t in tones])
    assert X.shape[1] == 14 and len(lab) == X.shape[0] and set(lab) <= {0, 1, 2, 3}
    X2, lab2 = T.utterance_features(y, words, [5, 5, 5, 5])  # neutral tones are skipped
    assert len(lab2) == 0
