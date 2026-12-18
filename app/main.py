import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import alignment, db, mapping, processing, tone_model
from .accent_lookup import lookup

MAX_BYTES = 5 * 1024 * 1024
MAX_SEC, MIN_SEC = 5.0, 0.15
ALLOWED_EXT = {"wav", "m4a"}

app = FastAPI(title="Tone Transfer")
MODEL = tone_model.load()  # None = fall back to the hand-set contour rules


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
    return {"ok": True, "model": None if MODEL is None else MODEL.meta}


@app.post("/api/compare")
def compare(learner: UploadFile = File(...), reference: UploadFile | None = File(None), word: str = Form(...),
            accent: str = Form("0"), method: str = Form("acoustic"), basis: str = Form("tone"),
            threshold: float = Form(2.0)):
    if method not in ("rule", "acoustic") or basis not in ("hl", "tone"):
        raise HTTPException(400, "Invalid method or basis.")
    try:
        morae = mapping.split_morae(word)
    except ValueError as e:
        raise HTTPException(400, str(e))
    n = len(morae)
    warnings, acc_text, acc_hl, src = [], accent.strip(), None, "user"
    if method == "rule":  # the reference H/L comes from the accent entry
        if not acc_text:
            found = lookup("".join(morae))
            if found is None or found > n:
                raise HTTPException(400, "Enter an accent number (0 = heiban).")
            acc_text, src = str(found), "pyopenjtalk"
        try:
            acc_hl, w = mapping.parse_accent(acc_text, n)
        except ValueError as e:
            raise HTTPException(400, f"Accent: {e}")
        if w:
            warnings.append(w)
    yl = read_audio(learner, "Your speech")
    yr = read_audio(reference, "Reference") if reference is not None and reference.filename else None
    if method == "acoustic" and yr is None:
        raise HTTPException(400, "Acoustic mapping needs a reference recording.")
    er, el, why = alignment.align(yr, yl, morae)
    try:
        B = processing.analyse(yl, n, el)
        A = processing.analyse(yr, n, er) if yr is not None else None
    except ValueError as e:
        if method == "acoustic" or "Your" in str(e) or yr is None:
            raise HTTPException(400, str(e))
        A = None
    try:
        ph = alignment.pronunciation(morae)[0]
        exp_n = sum(1 for p in ph if p.rstrip("ː") in ("a", "i", "ɯ", "e", "o", "ɴ"))
        may_devoice = sum(1 for p in ph if p in ("i", "ɯ"))  # high vowels often lose voicing, so undercounts are tolerated
    except ValueError:
        exp_n, may_devoice = n, 0
    for label, y in (("The reference", yr), ("Your recording", yl)):
        if y is None:
            continue
        got = processing.count_nuclei(y)
        if got > exp_n or got < exp_n - may_devoice:
            warnings.append(f"{label} seems to contain about {got} syllable{'s' if got != 1 else ''}, but this word "
                            f"has {n} morae (about {exp_n} syllable{'s' if exp_n != 1 else ''}). Check that you recorded the right word; the comparison may not be meaningful.")
    ua = mapping.annotate(B["morae"], method, threshold, model=MODEL)
    if method == "rule":
        ra = {"hl": acc_hl, "tone": mapping.tone_rule(acc_hl), "flat": False, "est": None}
    else:
        ra = mapping.annotate(A["morae"], method, threshold, model=MODEL)
    same = [a == b for a, b in zip(ra[basis], ua[basis])]
    if method == "rule":
        note = (f"Reference H/L comes from your accent entry ({acc_text}) and fixed rules; your H/L comes from your "
                f"recording's pitch. A mora before a drop is T4 even if it is also a rise.")
        if A is not None:
            note += " The reference recording is shown in the graph only."
        note += f" Estimated accent number from your pitch: {ua['est']}."
    else:
        note = (f"H/L and tone both come from each recording's pitch. Estimated accent number from pitch: "
                f"reference {ra['est']}, you {ua['est']}.")
    if method == "acoustic" and MODEL is not None:
        note += (f" Tones come from a classifier ({MODEL.meta.get('kind', 'unknown')}): "
                 f"{MODEL.meta.get('warning', '')} Percentages are its confidence.")
    elif ua["flat"] or ra["flat"]:
        note += " A recording is nearly flat (under 1.5 semitones), so treat its labels with caution."
    if el is None:
        hows = {"pauses": "pauses between voiced stretches", "equal": "equal time slices"}
        used = sorted({hows.get(x["segmentation"], "equal time slices") for x in (A, B) if x is not None})
        note += f" Mora boundaries came from {' and '.join(used)} because forced alignment was unavailable ({why})."
    else:
        bad = [k for k, x in (("the reference", A), ("your recording", B)) if x is not None and not x["aligned"]]
        note += (" Mora boundaries from Montreal Forced Aligner." if not bad else
                 f" Forced alignment was rejected for {' and '.join(bad)} (it did not match the voiced part), so equal time slices were used there.")
    if src == "pyopenjtalk":
        note += f" Accent {acc_text} came from pyopenjtalk and is unverified; confirm it in OJAD."
    rid = db.save(word, acc_text if method == "rule" else None, method, basis, threshold, n, sum(same),
                  {"reference": ra, "learner": ua, "same": same})
    plot = lambda x: {"z": x["z"], "hz": x["hz"], "bounds": x["bounds"]} if x is not None else {}
    return {"id": rid, "morae": morae, "reference": {**ra, **plot(A)}, "learner": {**ua, **plot(B)},
            "classifier": None if MODEL is None or method == "rule" else MODEL.meta.get("kind"),
            "reference_source": "accent number" if method == "rule" else "recording",
            "alignment": {"reference": None if A is None else ("mfa" if A["aligned"] else "equal-split"),
                          "learner": "mfa" if B["aligned"] else "equal-split"},
            "warnings": warnings, "same": same, "hits": sum(same), "note": note}


@app.get("/api/history")
def history(limit: int = 50):
    return db.history(min(max(limit, 1), 500))


@app.get("/api/history.csv")
def history_csv():
    return PlainTextResponse(db.export_csv(), media_type="text/csv")


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "static"), html=True), name="static")
