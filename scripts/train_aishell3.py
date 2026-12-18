"""Train the tone classifier on REAL Mandarin speech (AISHELL-3). Not run in the sandbox that built this file:
the corpus host was blocked there, so the parsing below follows the published layout and is UNVERIFIED on real files.
Check the licence/terms of AISHELL-3 yourself before use (OpenSLR 93).

  1. Download + unpack AISHELL-3 (https://www.openslr.org/93/). Expected:  <root>/{train,test}/content.txt  and  wav/<speaker>/*.wav
  2. python scripts/train_aishell3.py prepare --root <root> --out work     (16 kHz wavs + transcripts for MFA)
  3. micromamba create -n aligner -c conda-forge montreal-forced-aligner   (once)
     mfa model download acoustic mandarin_mfa ; mfa model download dictionary mandarin_china_mfa
     mfa align work/corpus/train mandarin_china_mfa mandarin_mfa work/aligned/train --clean --output_format long_textgrid
     mfa align work/corpus/test  mandarin_china_mfa mandarin_mfa work/aligned/test  --clean --output_format long_textgrid
  4. PYTHONPATH=. python scripts/train_aishell3.py train --out work --model app/models/tone_clf.json
Neutral-tone syllables are skipped. Third-tone sandhi (T3 before T3) is skipped unless --keep-sandhi.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

PINYIN = re.compile(r"^[a-zA-Züv:]+[1-5]$")


def parse_content_line(line: str):
    """'SSB00050001.wav<TAB>广 guang3 州 zhou1 ...' -> (utt_id, characters, tones). Returns None on mismatch."""
    parts = line.strip().split(None, 1)
    if len(parts) < 2:
        return None
    utt, rest = parts[0].replace(".wav", ""), parts[1].split()
    chars = [t for t in rest if not PINYIN.match(t)]
    tones = [int(t[-1]) for t in rest if PINYIN.match(t)]
    return (utt, chars, tones) if chars and len(chars) == len(tones) else None


def speaker_of(utt: str) -> str:
    return utt[:7]  # SSB0005 from SSB00050001


def prepare(root, out, ffmpeg="ffmpeg"):
    for split in ("train", "test"):
        cdir = os.path.join(out, "corpus", split)
        n = 0
        for line in open(os.path.join(root, split, "content.txt"), encoding="utf-8"):
            r = parse_content_line(line)
            if not r:
                continue
            utt, chars, _ = r
            src = os.path.join(root, split, "wav", speaker_of(utt), utt + ".wav")
            if not os.path.exists(src):
                continue
            d = os.path.join(cdir, speaker_of(utt))
            os.makedirs(d, exist_ok=True)
            subprocess.run([ffmpeg, "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", f"{d}/{utt}.wav"], check=True)
            open(f"{d}/{utt}.lab", "w", encoding="utf-8").write(" ".join(chars))
            n += 1
        print(split, n, "utterances prepared in", cdir)


def utterance_features(y, words, tones, skip_sandhi=True):
    """words: [(start_s, end_s)] one per syllable in order; tones: lexical tone digits. Returns (X, labels)."""
    from app import processing as P
    from app import tone_model as TM
    n = len(words)
    edges = [words[0][0]] + [(words[i][1] + words[i + 1][0]) / 2 for i in range(n - 1)] + [words[-1][1]]
    r = P.analyse(y, n, edges)
    if not r["aligned"]:
        return np.empty((0, len(TM.FEATURES))), []
    X, lab = [], []
    for i, t in enumerate(tones):
        if t not in (1, 2, 3, 4) or r["morae"][i]["voiced"] < 0.3:
            continue
        if skip_sandhi and t == 3 and i + 1 < n and tones[i + 1] == 3:
            continue
        X.append(TM.feature_vector(r["morae"], i)), lab.append(t - 1)
    return (np.array(X) if X else np.empty((0, len(TM.FEATURES)))), lab


def load_split(out, root, split, skip_sandhi, limit=None):
    from app import alignment, processing
    tones_by_utt = {}
    for line in open(os.path.join(root, split, "content.txt"), encoding="utf-8"):
        r = parse_content_line(line)
        if r:
            tones_by_utt[r[0]] = r[2]
    X, y, spk = [], [], []
    done = 0
    for dp, _, files in os.walk(os.path.join(out, "aligned", split)):
        for f in files:
            if not f.endswith(".TextGrid"):
                continue
            utt = f[:-9]
            tones = tones_by_utt.get(utt)
            iv = [(a, b) for a, b, t in alignment.parse_phones_tier(os.path.join(dp, f), "words") if t not in ("<eps>", "spn")]
            if tones is None or len(iv) != len(tones):
                continue  # word/syllable count mismatch: skip rather than guess
            wav = os.path.join(out, "corpus", split, speaker_of(utt), utt + ".wav")
            try:
                a, lab = utterance_features(processing.decode(open(wav, "rb").read()), iv, tones, skip_sandhi)
            except (ValueError, OSError):
                continue
            if len(lab):
                X.append(a)
                y += lab
                spk += [speaker_of(utt)] * len(lab)
            done += 1
            if limit and done >= limit:
                break
    return (np.vstack(X) if X else np.empty((0, 14))), np.array(y), np.array(spk)


def train(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from app import tone_model as TM
    Xtr, ytr, str_ = load_split(args.out, args.root, "train", not args.keep_sandhi, args.limit)
    Xte, yte, ste = load_split(args.out, args.root, "test", not args.keep_sandhi, args.limit)
    if not len(ytr) or not len(yte):
        sys.exit("No aligned data found. Run the prepare and mfa align steps first.")
    overlap = set(str_) & set(ste)
    print("train syllables", len(ytr), "test syllables", len(yte), "speaker overlap:", len(overlap))
    if overlap:
        print("WARNING: train and test share speakers; accuracy is not speaker-independent")
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=3000, random_state=0).fit((Xtr - mean) / std, ytr)
    pred = clf.predict((Xte - mean) / std)
    acc, f1 = float((pred == yte).mean()), float(f1_score(yte, pred, average="macro"))
    print("held-out accuracy", round(acc, 3), "macro-F1", round(f1, 3))
    print(confusion_matrix(yte, pred))
    TM.save(args.model, clf, mean, std, {
        "kind": "AISHELL-3 trained", "trained_on": "AISHELL-3 train split, MFA mandarin_mfa syllable boundaries",
        "n_train": int(len(ytr)), "n_test": int(len(yte)), "heldout_accuracy": round(acc, 3), "macro_f1": round(f1, 3),
        "speaker_overlap": len(overlap), "skip_sandhi": not args.keep_sandhi,
        "warning": "Mandarin syllables, not Japanese morae: applying it to Japanese is an untested transfer."})
    print("saved", args.model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train"])
    ap.add_argument("--root"), ap.add_argument("--out", default="work")
    ap.add_argument("--model", default="app/models/tone_clf.json")
    ap.add_argument("--keep-sandhi", action="store_true"), ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    prepare(a.root, a.out) if a.cmd == "prepare" else train(a)
