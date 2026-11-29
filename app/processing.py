"""Audio layer: decode (ffmpeg), F0 (Praat via parselmouth), per-mora features."""
import subprocess
import tempfile

import numpy as np
import parselmouth

SR = 16000
HOP = 0.01


def decode(data: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(data)
        f.flush()
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                           capture_output=True)
    if p.returncode or not p.stdout:
        raise ValueError("Audio could not be decoded.")
    return np.frombuffer(p.stdout, dtype=np.float32)


def f0_semitones(y: np.ndarray) -> np.ndarray:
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
    return st


def boundaries(y: np.ndarray, st: np.ndarray, n: int, a: int, b: int) -> np.ndarray:
    """Mora edges as frame indices within [a, b]. PLACEHOLDER: equal split.
    Replace with Montreal Forced Aligner output for real mora boundaries."""
    return np.linspace(0, b - a + 1, n + 1).astype(int)


def analyse(y: np.ndarray, n: int) -> dict:
    st = f0_semitones(y)
    idx = np.flatnonzero(~np.isnan(st))
    if len(idx) < 10:
        raise ValueError("Too little voiced pitch found. Record closer to the microphone in a quiet room.")
    a, b = int(idx[0]), int(idx[-1])
    seg = st[a:b + 1].copy()
    voiced = ~np.isnan(seg)
    if len(seg) < 2 * n:
        raise ValueError("The voiced part is too short for this many morae.")
    x = np.arange(len(seg))
    seg = np.interp(x, x[voiced], seg[voiced])
    vals = st[idx]
    mu, sd = vals.mean(), vals.std() or 1.0
    z = (seg - mu) / sd
    e = boundaries(y, st, n, a, b)
    morae = []
    for k in range(n):
        s, t = int(e[k]), max(int(e[k]) + 1, int(e[k + 1]))
        xs = seg[s:t]
        slope = float(np.polyfit(np.arange(len(xs)), xs, 1)[0] / HOP) if len(xs) > 2 else 0.0
        morae.append({"st": float(xs.mean()), "z": float(z[s:t].mean()), "slope": slope,
                      "voiced": float(voiced[s:t].mean())})
    return {"z": z.tolist(), "morae": morae}
