import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import alignment, db, mapping, processing
from .accent_lookup import lookup

MAX_BYTES = 5 * 1024 * 1024
MAX_SEC, MIN_SEC = 5.0, 0.15
ALLOWED_EXT = {"wav", "m4a"}

app = FastAPI(title="Tone Transfer")


def read_audio(f: UploadFile, label: str):
    ext = f.filename.rsplit(".", 1)[-1].lower() if f.filename and "." in f.filename else ""
    if ext and ext not in ALLOWED_EXT:  # browser recordings arrive without an extension
        raise HTTPException(400, f"{label}: only .wav and .m4a files are accepted.")
    data = f.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(400, f"{label}: file is over 5 MB.")
    try:
        y = processing.decode(data)
    except ValueError as e:
        raise HTTPException(400, f"{label}: {e}")
    dur = len(y) / processing.SR
    if dur > MAX_SEC or dur < MIN_SEC:
        raise HTTPException(400, f"{label}: audio must be {MIN_SEC}-{MAX_SEC} s (one word).")
    return y


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/compare")
def compare(reference: UploadFile = File(...), learner: UploadFile = File(...), word: str = Form(...),
            accent: str = Form(""), method: str = Form("rule"), basis: str = Form("hl"),
            threshold: float = Form(2.0)):
    if method not in ("rule", "acoustic") or basis not in ("hl", "tone"):
        raise HTTPException(400, "Invalid method or basis.")
    try:
        morae = mapping.split_morae(word)
    except ValueError as e:
        raise HTTPException(400, str(e))
    n = len(morae)
    acc, src = None, None
    if accent.strip() != "":
        if not accent.strip().isdigit() or int(accent) > n:
            raise HTTPException(400, f"Accent number must be 0 to {n}.")
        acc, src = int(accent), "user"
    else:
        found = lookup("".join(morae))
        if found is not None and found <= n:
            acc, src = found, "pyopenjtalk"
    yr, yl = read_audio(reference, "Reference"), read_audio(learner, "Your speech")
    try:
        er, el, why = alignment.align(yr, yl, morae)
        A, B = processing.analyse(yr, n, er), processing.analyse(yl, n, el)
    except ValueError as e:
        raise HTTPException(400, str(e))
    try:
        ph = alignment.pronunciation(morae)[0]
        exp_n = sum(1 for p in ph if p.rstrip("ː") in ("a", "i", "ɯ", "e", "o", "ɴ"))
        may_devoice = sum(1 for p in ph if p in ("i", "ɯ"))  # high vowels often lose voicing, so undercounts are tolerated
    except ValueError:
        exp_n, may_devoice = n, 0
    warnings = []
    for label, y in (("The reference", yr), ("Your recording", yl)):
        got = processing.count_nuclei(y)
        if got > exp_n or got < exp_n - may_devoice:
            warnings.append(f"{label} seems to contain about {got} syllable{'s' if got != 1 else ''}, but this word "
                            f"has {n} morae (about {exp_n} syllable{'s' if exp_n != 1 else ''}). Check that you recorded the right word; the comparison may not be meaningful.")
    ra = mapping.annotate(A["morae"], method, threshold)
    ua = mapping.annotate(B["morae"], method, threshold)
    same = [a == b for a, b in zip(ra[basis], ua[basis])]
    exp = None
    if acc is not None:
        hl = mapping.hl_from_accent(n, acc)
        exp = {"hl": hl, "tone": mapping.tone_rule(hl)}
    note = f"Estimated accent number from pitch: reference {ra['est']}, you {ua['est']}."
    if ra["flat"] or ua["flat"]:
        note += " A recording is nearly flat (under 1.5 semitones), so all morae were marked L; treat with caution."
    if method == "rule":
        note += " A mora before a drop is T4 even if it is also a rise."
    if er is None:
        note += f" Mora boundaries are equal time slices because alignment was unavailable ({why})."
    else:
        bad = [k for k, x in (("the reference", A), ("your recording", B)) if not x["aligned"]]
        note += (" Mora boundaries from Montreal Forced Aligner." if not bad else
                 f" Forced alignment was rejected for {' and '.join(bad)} (it did not match the voiced part), so equal time slices were used there.")
    if src == "pyopenjtalk":
        note += f" Dictionary accent {acc} came from pyopenjtalk and is unverified; confirm it in OJAD."
    rid = db.save(word, acc, method, basis, threshold, n, sum(same),
                  {"reference": ra, "learner": ua, "same": same})
    return {"id": rid, "morae": morae, "reference": {**ra, "z": A["z"], "hz": A["hz"], "bounds": A["bounds"]}, "learner": {**ua, "z": B["z"], "hz": B["hz"], "bounds": B["bounds"]},
            "alignment": {"reference": "mfa" if A["aligned"] else "equal-split", "learner": "mfa" if B["aligned"] else "equal-split"}, "warnings": warnings, "expected": exp, "same": same, "hits": sum(same), "note": note}


@app.get("/api/history")
def history(limit: int = 50):
    return db.history(min(max(limit, 1), 500))


@app.get("/api/history.csv")
def history_csv():
    return PlainTextResponse(db.export_csv(), media_type="text/csv")


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "static"), html=True), name="static")
