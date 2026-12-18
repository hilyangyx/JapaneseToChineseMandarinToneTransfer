"""Audio layer: decode (ffmpeg), F0 (Praat via parselmouth), per-mora features."""
import subprocess
import tempfile

import numpy as np
import parselmouth

SR = 16000
HOP = 0.01
EDGE = 4     # frames (40 ms) dropped at each end of the voiced span (onset/offset jitter)
CORE = 0.2   # fraction trimmed from each side of every mora (transition zones)
MIN_SPAN = 4.0   # semitones: smallest speaker range used to scale "level"
CONTOUR_PTS = 8  # points of the time-normalised within-mora contour
MIN_COVER = 0.7  # aligned morae must cover at least 70% of the voiced span
ISLAND_GAP = 10  # frames (100 ms): unvoiced gap that separates voiced stretches (pause-based segmentation)
SMOOTH = 5   # median-filter width in frames


def decode(data: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(data)
        f.flush()
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                           capture_output=True)
    if p.returncode or not p.stdout:
        raise ValueError("Audio could not be decoded.")
    return np.frombuffer(p.stdout, dtype=np.float32)


def f0_semitones(y: np.ndarray):
    pitch = parselmouth.Sound(y.astype(np.float64), SR).to_pitch_ac(
        time_step=HOP, pitch_floor=70, pitch_ceiling=500)
    f = pitch.selected_array["frequency"]
    st = np.where(f > 0, 12 * np.log2(np.maximum(f, 1) / 100), np.nan)
    last = None
    for i, v in enumerate(st):  # drop octave-jump outliers
        if np.isnan(v):
            continue
        if last and i - last[0] < 4 and abs(v - last[1]) > 7:
            st[i] = np.nan
            continue
        last = (i, v)
    return st, float(pitch.xs()[0])


def count_nuclei(y: np.ndarray) -> int:
    """Rough syllable-nucleus count: voiced intensity peaks with >= 2 dB dips (de Jong & Wempe 2009 style).
    A heuristic: devoiced vowels can be missed and very smooth vowel sequences can merge."""
    st, t0 = f0_semitones(y)
    inten = parselmouth.Sound(y.astype(np.float64), SR).to_intensity(minimum_pitch=70, time_step=HOP)
    v = median_smooth(np.array(inten.values[0]), 3)
    idx = np.round((np.array(inten.xs()) - t0) / HOP).astype(int)
    voiced = np.array([0 <= i < len(st) and not np.isnan(st[i]) for i in idx])
    thr, peaks, last, low = v.max() - 25, 0, None, None
    for i in range(1, len(v) - 1):
        if last is not None:
            low = min(low, v[i])
        if v[i] > v[i - 1] and v[i] >= v[i + 1] and v[i] > thr and voiced[i]:
            if last is None or min(last, v[i]) - low >= 2:
                peaks, last, low = peaks + 1, v[i], v[i]
            elif v[i] > last:  # same syllable, higher peak
                last, low = v[i], v[i]
    return peaks


def boundaries(y: np.ndarray, st: np.ndarray, n: int, a: int, b: int) -> np.ndarray:
    """Mora edges as frame indices within [a, b]. PLACEHOLDER: equal split.
    Replace with Montreal Forced Aligner output for real mora boundaries."""
    return np.linspace(0, b - a + 1, n + 1).astype(int)


def median_smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) < w:
        return x
    pad = np.pad(x, w // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=1)


def voiced_islands(voiced: np.ndarray, gap: int):
    """(start, end) frame pairs of voiced stretches; unvoiced gaps shorter than `gap` frames are bridged."""
    idx = np.flatnonzero(voiced)
    if not len(idx):
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p - 1 >= gap:
            out.append((s, p))
            s = i
        p = i
    return out + [(s, p)]


def analyse(y: np.ndarray, n: int, edges=None) -> dict:
    """edges: n+1 mora boundary times in seconds (forced alignment). Without them, boundaries come from pauses
    when the recording has exactly n voiced stretches, otherwise from equal time slices."""
    st, t0 = f0_semitones(y)
    idx = np.flatnonzero(~np.isnan(st))
    if len(idx) < 10:
        raise ValueError("Too little voiced pitch found. Record closer to the microphone in a quiet room.")
    a, b = int(idx[0]), int(idx[-1])
    if len(idx) - 2 * EDGE >= max(10, 3 * n):  # trim unstable onset/offset frames
        a, b = int(idx[EDGE]), int(idx[-1 - EDGE])
    seg = st[a:b + 1].copy()
    voiced = ~np.isnan(seg)
    L = len(seg)
    if L < 2 * n:
        raise ValueError("The voiced part is too short for this many morae.")
    x = np.arange(L)
    seg = median_smooth(np.interp(x, x[voiced], seg[voiced]), SMOOTH)
    mu, sd = seg[voiced].mean(), seg[voiced].std() or 1.0
    z = (seg - mu) / sd
    aligned, how = edges is not None, "equal"
    if aligned:  # reject alignments that cover too little of the voiced span
        ta, tb = t0 + a * HOP, t0 + b * HOP
        cover = (min(edges[-1], tb) - max(edges[0], ta)) / (tb - ta)
        aligned = cover >= MIN_COVER and (edges[-1] - edges[0]) / (tb - ta) <= 1.6
    if aligned:
        e = np.clip(np.round((np.asarray(edges) - t0) / HOP).astype(int) - a, 0, L)
        e, how = np.maximum.accumulate(e), "mfa"
    else:
        isl = voiced_islands(voiced, ISLAND_GAP)
        if len(isl) == n:
            e = np.array([0] + [(isl[k][1] + isl[k + 1][0] + 1) // 2 for k in range(n - 1)] + [L])
            how = "pauses"
        else:
            e = boundaries(y, st, n, a, b)
    lo, hi = np.percentile(seg[voiced], 5), np.percentile(seg[voiced], 95)
    centre, span = (lo + hi) / 2, max(hi - lo, MIN_SPAN)  # range floor: a flat recording stays near 0.5
    morae, spans = [], []
    for k in range(n):
        s, t = int(e[k]), max(int(e[k]) + 1, int(e[k + 1]))
        empty = e[k + 1] <= e[k]
        if empty:  # mora lies outside the voiced span (e.g. devoiced): no pitch evidence
            s = min(s, L - 1)
            t = s + 1
        vi = np.flatnonzero(voiced[s:t]) + s
        w = seg[vi] if len(vi) >= 3 else seg[s:t]  # pitch from voiced frames only, never interpolated gaps
        spans.append((int(vi[0]), int(vi[-1])) if len(vi) else None)
        if len(w) >= 8:  # drop 10% each side: boundary jitter
            c0 = len(w) // 10
            w = w[c0:len(w) - c0]
        p = max(1, len(w) // 3)
        med = float(np.median(w))
        slope = float(np.polyfit(np.arange(len(w)), w, 1)[0] / HOP) if len(w) > 2 else 0.0
        morae.append({"start": float(np.median(w[:p])), "end": float(np.median(w[-p:])),
                      "mid": float(np.median(w[p:-p])) if len(w) > 2 * p else med,
                      "level": float(0.5 + (med - centre) / span),
                      "contour": [round(float(v), 3) for v in np.interp(np.linspace(0, len(w) - 1, CONTOUR_PTS), np.arange(len(w)), w)],
                      "dur": float(len(vi) * HOP),
                      "st": med, "z": float((med - mu) / sd), "slope": slope,
                      "voiced": 0.0 if empty else float(voiced[s:t].mean()),
                      "gap_prev": 9.9, "gap_next": 9.9})
    for k in range(n - 1):  # unvoiced time between neighbouring morae, in seconds
        if spans[k] and spans[k + 1]:
            g = (spans[k + 1][0] - spans[k][1] - 1) * HOP
            morae[k]["gap_next"] = morae[k + 1]["gap_prev"] = max(0.0, g)
    hz = 100 * 2 ** (seg / 12)  # real pitch (smoothed, trimmed), not speaker-normalised
    return {"aligned": aligned, "segmentation": how, "bounds": [round(float(v) / L, 4) for v in e],
            "z": z.tolist(), "hz": [round(float(v), 1) for v in hz], "morae": morae}
