"""Synthetic Mandarin-like tone sequences. PLACEHOLDER data: Chao-letter contours + a simple coarticulation model.
It encodes assumptions, not measurements of real speech. Used only to ship a default model and for tests."""
import numpy as np

from app import processing as P

SR = P.SR
CHAO = {0: ([0, 1], [5, 5]), 1: ([0, 1], [3, 5]), 2: ([0, .5, 1], [2, 1, 4]), 3: ([0, 1], [5, 1])}  # T1..T4
CHAO_T3_SHORT = ([0, 1], [2, 1])  # half-third (21), common in running speech


def contour(tone, n, rng_st, rng, short_t3):
    x, v = CHAO_T3_SHORT if (tone == 2 and short_t3) else CHAO[tone]
    c = np.interp(np.linspace(0, 1, n), x, v)
    c = (c - 3) / 4 * rng_st                              # semitones around the speaker's mid line
    wob = np.convolve(rng.normal(0, 1, n + 20), np.ones(21) / 21, mode="valid")[:n]
    return c + wob * rng.uniform(0.2, 0.9)


def make_sequence(rng, k=None, continuous=None):
    """Return (audio, tones(0..3), edges[k+1], continuous)."""
    k = k or int(rng.integers(3, 6))
    continuous = bool(rng.random() < 0.5) if continuous is None else continuous
    tones = rng.integers(0, 4, k)
    if rng.random() < 0.2:  # same tone repeated: no pitch range to anchor "level" (e.g. a flat T1 T1 T1)
        tones = np.full(k, rng.integers(0, 4))
    base = rng.uniform(95, 260)
    rng_st = rng.uniform(4.5, 10.0)
    f0s, amps, edges, t = [], [], [], 0.0
    prev_end = None
    for i, tone in enumerate(tones):
        dur = rng.uniform(0.10, 0.38)
        n = int(dur * SR)
        c = contour(tone, n, rng_st, rng, rng.random() < 0.5)
        if continuous and prev_end is not None:          # carry-over from the previous syllable
            tau = rng.uniform(0.02, 0.07) * SR
            c = c + (prev_end - c[0]) * rng.uniform(0.3, 0.9) * np.exp(-np.arange(n) / tau)
        a = np.ones(n)
        if continuous:
            ramp = int(0.02 * SR)
            a[:ramp] *= np.linspace(0.5, 1, ramp)
            a[-ramp:] *= np.linspace(1, 0.5, ramp)
        edges.append(t)
        f0s.append(c), amps.append(a)
        t += dur
        prev_end = c[-1]
        if not continuous and i < k - 1:
            gap = rng.uniform(0.22, 0.45)
            g = int(gap * SR)
            f0s.append(np.full(g, c[-1])), amps.append(np.zeros(g))
            t += gap
            edges[-1] = edges[-1]  # boundary placed below
    if not continuous:  # boundaries in the middle of the pauses
        edges, t, out = [], 0.0, []
        for i in range(k):
            out.append(t)
            t += len(f0s[2 * i]) / SR
            if i < k - 1:
                out[-1] = out[-1]
                t += len(f0s[2 * i + 1]) / SR
        starts = out
        ends = [starts[i] + len(f0s[2 * i]) / SR for i in range(k)]
        edges = [starts[0]] + [(ends[i] + starts[i + 1]) / 2 for i in range(k - 1)] + [ends[-1]]
    else:
        edges.append(t)
    f_st = np.concatenate(f0s)
    f = base * 2 ** (f_st / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum(np.sin(h * ph) / h for h in range(1, 6)) * 0.2 * np.concatenate(amps)
    y = y + rng.normal(0, 0.2 * 10 ** (-rng.uniform(25, 35) / 20) / 3, len(y))
    return y.astype(np.float32), tones, edges, continuous


def dataset(n_seq, seed):
    """Features (via the real analysis pipeline, true boundaries) and labels."""
    from app import tone_model as TM
    rng = np.random.default_rng(seed)
    X, y, grp = [], [], []
    for s in range(n_seq):
        audio, tones, edges, cont = make_sequence(rng)
        try:
            r = P.analyse(audio, len(tones), edges)
        except ValueError:
            continue
        if not r["aligned"]:
            continue
        for i, t in enumerate(tones):
            if r["morae"][i]["voiced"] >= 0.3:
                X.append(TM.feature_vector(r["morae"], i)), y.append(int(t)), grp.append(s)
    return np.array(X), np.array(y), np.array(grp)
