"""Mapping layer: mora split, H/L patterns, tone mapping. No audio code here."""
import re

SMALL = "ゃゅょぁぃぅぇぉゎ"


def split_morae(text: str) -> list[str]:
    k = re.sub(r"\s+", "", text)
    k = "".join(chr(ord(c) - 0x60) if "\u30A1" <= c <= "\u30F6" else c for c in k)
    if not k or not re.fullmatch(r"[\u3041-\u3096ー]+", k):
        raise ValueError("Use hiragana or katakana only.")
    out: list[str] = []
    for c in k:
        if c in SMALL and out:
            out[-1] += c
        else:
            out.append(c)
    return out


def hl_from_accent(n: int, k: int) -> list[str]:
    """Tokyo accent number k (0 = heiban, 1 = atamadaka, k = nucleus mora) to H/L."""
    if k == 1:
        return ["H" if i == 0 else "L" for i in range(n)]
    if k == 0:
        return ["L" if i == 0 else "H" for i in range(n)]
    return ["L" if i == 0 else ("H" if i < k else "L") for i in range(n)]


def hl_from_pitch(means_st: list[float], min_range: float = 1.5):
    mx, mn = max(means_st), min(means_st)
    flat = (mx - mn) < min_range
    t = (mx + mn) / 2
    return [("H" if (not flat and s >= t) else "L") for s in means_st], flat


def tone_rule(hl: list[str]) -> list[str]:
    """L=T3; H before a drop=T4 (wins over rise); L->H=T2; other H=T1."""
    out = []
    for i, h in enumerate(hl):
        nxt = hl[i + 1] if i + 1 < len(hl) else None
        prv = hl[i - 1] if i > 0 else None
        out.append("T3" if h == "L" else "T4" if nxt == "L" else "T2" if prv == "L" else "T1")
    return out


def tone_acoustic(morae: list[dict], thr: float, flat: bool = False) -> list[str]:
    """flat=True: pitch range too small to tell levels apart, so every mora is a level tone (T1).
    Without this, z-scoring blows up tiny jitter and splits a flat contour into T1/T3."""
    if flat:
        return ["T1"] * len(morae)
    out = []
    for i, m in enumerate(morae):
        dn = morae[i + 1]["st"] - m["st"] if i + 1 < len(morae) else 0.0
        dp = m["st"] - morae[i - 1]["st"] if i > 0 else 0.0
        if i + 1 < len(morae) and dn <= -thr:
            out.append("T4")
        elif i > 0 and dp >= thr:
            out.append("T2")
        else:
            out.append("T1" if m["z"] >= 0 else "T3")
    return out


def annotate(morae: list[dict], method: str, thr: float, min_voiced: float = 0.3) -> dict:
    hl, flat = hl_from_pitch([m["st"] for m in morae])
    tone = tone_rule(hl) if method == "rule" else tone_acoustic(morae, thr, flat)
    # too little voiced signal (e.g. devoiced vowel) -> neutral tone
    tone = ["T0" if m["voiced"] < min_voiced else t for m, t in zip(morae, tone)]
    return {"hl": hl, "tone": tone, "flat": flat, "est": estimate_accent(hl)}


def estimate_accent(hl: list[str]) -> str:
    for i in range(len(hl) - 1):
        if hl[i] == "H" and hl[i + 1] == "L":
            return str(i + 1)
    return "0 (or odaka; indistinguishable on one word)" if "H" in hl else "unclear"
