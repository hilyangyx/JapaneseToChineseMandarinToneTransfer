"""Per-mora tone classifier (T1-T4). Numpy-only at run time; trained offline (see scripts/).

Input per mora (all from app.processing.analyse):
  contour  8 points, time-normalised pitch inside the mora (semitones) -> shape = contour - its mean, / SCALE
  level    height in the speaker's own range (0.5 = middle)
  d_prev, d_next  mean-pitch change to the neighbouring mora, only in continuous speech (gap < PAUSE), else 0
  cont_prev, cont_next  1 if that neighbour is in continuous speech
  dur      voiced duration (s, capped at 0.5)
"""
import json
import os

import numpy as np

CLASSES = ["T1", "T2", "T3", "T4"]
SCALE = 6.0   # semitones
PAUSE = 0.20  # s: an unvoiced gap this long separates syllables; no context is used across it
DEFAULT_PATH = os.environ.get("TONE_MODEL") or os.path.join(os.path.dirname(__file__), "models", "tone_clf.json")
FEATURES = [f"shape{i}" for i in range(8)] + ["level", "d_prev", "d_next", "cont_prev", "cont_next", "dur"]


def feature_vector(morae: list, i: int) -> np.ndarray:
    m = morae[i]
    c = np.asarray(m["contour"], float)
    prv = morae[i - 1] if i > 0 else None
    nxt = morae[i + 1] if i + 1 < len(morae) else None
    cp = prv is not None and m.get("gap_prev", 9.9) < PAUSE
    cn = nxt is not None and m.get("gap_next", 9.9) < PAUSE
    dp = float(np.clip((m["st"] - prv["st"]) / SCALE, -2, 2)) if cp else 0.0
    dn = float(np.clip((nxt["st"] - m["st"]) / SCALE, -2, 2)) if cn else 0.0
    return np.r_[(c - c.mean()) / SCALE, m["level"], dp, dn, float(cp), float(cn), min(m.get("dur", 0.15), 0.5) / 0.5]


def feature_matrix(morae: list) -> np.ndarray:
    return np.vstack([feature_vector(morae, i) for i in range(len(morae))])


class ToneModel:
    def __init__(self, d: dict):
        self.classes = d["classes"]
        self.mean, self.std = np.asarray(d["mean"]), np.asarray(d["std"])
        self.W, self.b = np.asarray(d["W"]), np.asarray(d["b"])
        self.meta = d.get("meta", {})

    def proba(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.W.T + self.b
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, morae: list):
        p = self.proba(feature_matrix(morae))
        k = p.argmax(axis=1)
        return [self.classes[i] for i in k], [float(p[j, i]) for j, i in enumerate(k)]


def load(path: str = DEFAULT_PATH):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return ToneModel(json.load(f))


def save(path: str, clf, mean, std, meta: dict):
    """clf: fitted sklearn LogisticRegression with classes_ == [0,1,2,3] (T1..T4)."""
    d = {"classes": CLASSES, "mean": np.asarray(mean).tolist(), "std": np.asarray(std).tolist(),
         "W": clf.coef_.tolist(), "b": clf.intercept_.tolist(), "features": FEATURES, "meta": meta}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
