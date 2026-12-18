"""Mora boundaries from Montreal Forced Aligner (japanese_mfa model).

Needs env vars: MFA_BIN (or `mfa` on PATH) and MFA_ACOUSTIC_MODEL (path to japanese_mfa.zip).
If MFA is missing or fails, align() returns (None, None, reason) and the caller falls back to equal slices.
"""
import os
import re
import shutil
import subprocess
import tempfile
import wave

import numpy as np

SR = 16000
V = dict(zip("あいうえお", ["a", "i", "ɯ", "e", "o"]))
VP = ["a", "i", "ɯ", "e", "o"]
ROWS = {  # consonant for a/i/u/e/o of each kana row
    "あ": ["", "", "", "", ""], "か": ["k", "c", "k", "k", "k"], "が": ["ɡ"] * 5,
    "さ": ["s", "ɕ", "s", "s", "s"], "ざ": ["dz", "dʑ", "dz", "dz", "dz"],
    "た": ["t", "tɕ", "ts", "t", "t"], "だ": ["d", "dʑ", "dz", "d", "d"],
    "な": ["n", "ɲ", "n", "n", "n"], "は": ["h", "ç", "ɸ", "h", "h"],
    "ば": ["b", "bʲ", "b", "b", "b"], "ぱ": ["p", "pʲ", "p", "p", "p"],
    "ま": ["m", "mʲ", "m", "m", "m"], "ら": ["ɾ", "ɾʲ", "ɾ", "ɾ", "ɾ"],
}
GRID = {"あいうえお": "あ", "かきくけこ": "か", "がぎぐげご": "が", "さしすせそ": "さ", "ざじずぜぞ": "ざ",
        "たちつてと": "た", "だぢづでど": "だ", "なにぬねの": "な", "はひふへほ": "は", "ばびぶべぼ": "ば",
        "ぱぴぷぺぽ": "ぱ", "まみむめも": "ま", "らりるれろ": "ら"}
KANA = {}
for chars, row in GRID.items():
    for k, c in zip(chars, ROWS[row]):
        KANA[k] = ([c] if c else []) + [VP[chars.index(k)]]
KANA.update({"や": ["j", "a"], "ゆ": ["j", "ɯ"], "よ": ["j", "o"], "わ": ["w", "a"], "を": ["o"], "ん": ["ɴ"]})
YOON = {"き": "c", "ぎ": "ɟ", "し": "ɕ", "じ": "dʑ", "ぢ": "dʑ", "ち": "tɕ", "に": "ɲ", "ひ": "ç",
        "び": "bʲ", "ぴ": "pʲ", "み": "mʲ", "り": "ɾʲ"}
LONG_C = set("bː cː dː dzː dʑː hː kː mː nː pː sː tː tsː tɕː çː ɕː ɟː ɡː ɸː ɾː".split())


def mora_phones(m: str) -> list[str]:
    if m in KANA:
        return list(KANA[m])
    if len(m) == 2 and m[0] in YOON and m[1] in "ゃゅょ":
        return [YOON[m[0]], {"ゃ": "a", "ゅ": "ɯ", "ょ": "o"}[m[1]]]
    raise ValueError(f"No phone mapping for mora {m}")


def pronunciation(morae: list[str]):
    """Return (phones, pieces): pieces[i] lists (phone_index, part, parts) making up mora i.
    Long vowels and geminates are one MFA phone shared by two morae (part 0 / part 1 of 2)."""
    phones, pieces, long_ok = [], [], set()
    gem = None
    for i, m in enumerate(morae):
        prev = pieces[i - 1] if i else []
        pv = phones[prev[-1][0]].rstrip("ː") if prev else None
        if m == "ー" or (i and m in V and prev and (V[m] == pv or (pv == "o" and m == "う") or (pv == "e" and m == "い"))):
            if not prev or pv not in VP or prev[-1][0] in long_ok:
                raise ValueError("Unsupported long vowel")
            idx = prev[-1][0]
            phones[idx] += "ː"
            long_ok.add(idx)
            prev[-1] = (idx, 0, 2)
            pieces.append([(idx, 1, 2)])
            continue
        if m == "っ":
            gem = len(pieces)
            pieces.append([])
            continue
        ph = mora_phones(m)
        piece = []
        for j, p in enumerate(ph):
            if gem is not None and j == 0 and p + "ː" in LONG_C:
                phones.append(p + "ː")
                pieces[gem].append((len(phones) - 1, 0, 2))
                piece.append((len(phones) - 1, 1, 2))
            else:
                phones.append(p)
                piece.append((len(phones) - 1, 0, 1))
        gem = None
        pieces.append(piece)
    return phones, pieces


def parse_phones_tier(path: str, tier: str = "phones"):
    txt = open(path, encoding="utf-8").read()
    m = re.search(r'name = "%s".*?(?=\n\s*item \[\d+\]:|\Z)' % tier, txt, re.S)
    out = []
    for a, b, t in re.findall(r"xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = \"([^\"]*)\"", m.group(0) if m else ""):
        if t.strip() and t not in ("sil", "sp"):
            out.append((float(a), float(b), t))
    return out


def edges_from(intervals, pieces):
    ends, last = [], intervals[0][0]
    start = None
    for piece in pieces:
        for idx, part, parts in piece:
            s, e = intervals[idx][0], intervals[idx][1]
            if parts == 2:
                mid = (s + e) / 2
                s, e = (s, mid) if part == 0 else (mid, e)
            start = s if start is None else start
            last = max(last, e)
        ends.append(last)
    return [start if start is not None else intervals[0][0]] + ends


def _write_wav(path, y):
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())


def align(y_ref, y_usr, morae):
    """Return (edges_ref, edges_usr, reason). Edges are n+1 times in seconds, or None on failure."""
    mfa = os.environ.get("MFA_BIN") or shutil.which("mfa")
    model = os.environ.get("MFA_ACOUSTIC_MODEL")
    if not mfa or not model or not os.path.exists(model):
        return None, None, "MFA is not installed on this server"
    try:
        phones, pieces = pronunciation(morae)
    except ValueError as e:
        return None, None, str(e)
    with tempfile.TemporaryDirectory() as d:
        spks = [(k, y) for k, y in (("ref", y_ref), ("usr", y_usr)) if y is not None]
        for spk, y in spks:
            os.makedirs(f"{d}/corpus/{spk}")
            _write_wav(f"{d}/corpus/{spk}/{spk}.wav", y)
            open(f"{d}/corpus/{spk}/{spk}.lab", "w", encoding="utf-8").write("w")
        open(f"{d}/w.dict", "w", encoding="utf-8").write("w\t" + " ".join(phones) + "\n")
        cmd = [mfa, "align", f"{d}/corpus", f"{d}/w.dict", model, f"{d}/out", "--clean", "--num_jobs", "1",
               "--beam", "100", "--retry_beam", "400", "--output_format", "long_textgrid",
               "--no_use_mp", "-q"]
        try:
            env = {**os.environ, "PATH": os.path.dirname(os.path.abspath(mfa)) + os.pathsep + os.environ.get("PATH", "")}
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
        except subprocess.TimeoutExpired:
            return None, None, "MFA timed out"
        res = {}
        for spk, _ in spks:
            f = f"{d}/out/{spk}/{spk}.TextGrid"
            if not os.path.exists(f):
                return None, None, "MFA could not align this audio" + (f": {p.stderr[-120:]}" if p.returncode else "")
            iv = parse_phones_tier(f)
            if len(iv) != len(phones):
                return None, None, f"MFA returned {len(iv)} phones, expected {len(phones)}"
            res[spk] = edges_from(iv, pieces)
    return res.get("ref"), res.get("usr"), "mfa"
