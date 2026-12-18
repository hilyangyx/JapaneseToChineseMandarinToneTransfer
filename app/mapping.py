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


PAUSE = 0.20  # s: an unvoiced gap this long is a pause; pitch relations across it are not compared


def tone_acoustic(morae: list[dict], thr: float, flat: bool = False) -> list[str]:
    """Contour inside the mora decides first (how Mandarin tones are defined); neighbours only break ties.
    1. inside the mora (semitones, start/mid/end medians of thirds of its voiced frames):
         dip (start and end >= thr above mid), or low with a late rise -> T3     rise (end - start >= thr) -> T2
         fall (start - end >= thr) or peak (mid >= thr above start and end) -> T4
    2. level inside the mora, in continuous speech (gap to the neighbour < PAUSE):
         drop of >= thr to the next mora -> T4          rise of >= thr from the previous mora -> T2
    3. otherwise level: T1 if high in the speaker's own range, else T3.
    flat=True (recording has no usable pitch range): every mora is a level tone (T1)."""
    if flat:
        return ["T1"] * len(morae)
    out = []
    for i, m in enumerate(morae):
        st0, en0 = m.get("start", m["st"]), m.get("end", m["st"])
        mid = m.get("mid", (st0 + en0) / 2)
        level = m["level"] if "level" in m else (1.0 if m["z"] >= 0 else 0.0)
        nxt = morae[i + 1] if i + 1 < len(morae) else None
        prv = morae[i - 1] if i > 0 else None
        late_rise = en0 - st0 >= thr and mid - st0 < 0.25 * (en0 - st0) and level < 0.5  # low, then rises late
        if (st0 - mid >= thr and en0 - mid >= thr) or late_rise:
            t = "T3"
        elif en0 - st0 >= thr:
            t = "T2"
        elif st0 - en0 >= thr or (mid - st0 >= thr and mid - en0 >= thr):
            t = "T4"
        elif nxt is not None and m.get("gap_next", 0.0) < PAUSE and nxt["st"] - m["st"] <= -thr:
            t = "T4"
        elif prv is not None and m.get("gap_prev", 0.0) < PAUSE and m["st"] - prv["st"] >= thr:
            t = "T2"
        else:
            t = "T1" if level >= 0.5 else "T3"
        # in continuous speech a fall that continues straight on from a mora already marked T4 is that
        # mora's downstep landing, not a new falling tone
        if (t == "T4" and prv is not None and out and out[-1] == "T4" and m.get("gap_prev", 0.0) < PAUSE
                and abs(st0 - prv.get("end", prv["st"])) < thr):
            t = "T1" if level >= 0.5 else "T3"
        out.append(t)
    return out


def annotate(morae: list[dict], method: str, thr: float, min_voiced: float = 0.3, model=None) -> dict:
    """model: a tone_model.ToneModel. With method="acoustic" and a model, tones come from the classifier
    (no threshold, no flat-recording override; conf = its probability for the chosen tone).
    Without a model the hand-set contour rules (tone_acoustic) are used."""
    hl, flat = hl_from_pitch([m["st"] for m in morae])
    conf = None
    if method == "rule":
        tone = tone_rule(hl)
    elif model is not None:
        tone, conf = model.predict(morae)
    else:
        tone = tone_acoustic(morae, thr, flat)
    # too little voiced signal (e.g. devoiced vowel) -> neutral tone
    tone = ["T0" if m["voiced"] < min_voiced else t for m, t in zip(morae, tone)]
    return {"hl": hl, "tone": tone, "flat": flat, "est": estimate_accent(hl), "conf": conf}


def estimate_accent(hl: list[str]) -> str:
    for i in range(len(hl) - 1):
        if hl[i] == "H" and hl[i + 1] == "L":
            return str(i + 1)
    return "0 (or odaka; indistinguishable on one word)" if "H" in hl else "unclear"


def parse_accent(text: str, n: int):
    """Accent entry -> (H/L list, warning or None). Raises ValueError with a user-facing message.
    One number = Tokyo accent number (0 heiban, 1 atamadaka, k = drop after mora k).
    Several numbers separated by commas = the 1-based morae that are H, all others L (e.g. '2,3' in 4 morae = LHHL)."""
    parts = [p.strip() for p in text.split(",")]
    if any(p == "" for p in parts):
        raise ValueError("Remove empty entries between commas.")
    nums = []
    for p in parts:
        if p.startswith("-"):
            raise ValueError(f"{p} is less than 0.")
        if not re.fullmatch(r"\d+", p):
            raise ValueError(f'"{p}" is not a whole number.')
        nums.append(int(p))
    big = next((k for k in nums if k > n), None)
    if big is not None:
        raise ValueError(f"{big} is greater than the mora count ({n}).")
    if len(nums) == 1:
        return hl_from_accent(n, nums[0]), None
    if len(set(nums)) < len(nums):
        raise ValueError("Each mora can be listed only once.")
    if 0 in nums:
        raise ValueError("0 (heiban) cannot be combined with other numbers.")
    hl = ["H" if i + 1 in nums else "L" for i in range(n)]
    warn = "Unusual for Tokyo Japanese: the first two morae normally differ in pitch." if n > 1 and hl[0] == hl[1] else None
    return hl, warn
