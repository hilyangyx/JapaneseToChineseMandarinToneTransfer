# Tone Transfer

Check a learner's Japanese pitch accent against a reference recording, shown as Mandarin tones (T1-T4).
FastAPI backend, SQLite database, single-page front end. Stores results only, never audio.

## Layout
- `app/mapping.py`: mora split, H/L patterns, rule-based and acoustic tone mapping (no audio code)
- `app/processing.py`: ffmpeg decode, Praat F0 (parselmouth), per-mora features
- `app/accent_lookup.py`: optional pyopenjtalk accent lookup (unverified; confirm in OJAD)
- `app/db.py`: SQLite history and CSV export
- `app/main.py`: API (`POST /api/compare`, `GET /api/history`, `GET /api/history.csv`, `GET /api/health`)
- `static/index.html`: front end (served by the backend)
- `tests/`: mapping unit tests

## Run on your computer
1. Install Python 3.10+ and ffmpeg (macOS: `brew install ffmpeg`; Windows: `winget install ffmpeg`).
2. In this folder:
   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```
3. Open http://localhost:8000 (the microphone works on localhost).

Tests: `pip install -r requirements-dev.txt && python -m pytest tests`

## Put it online (Render, simplest)
Microphone recording needs HTTPS, which Render gives you automatically.
1. Create a GitHub account and a new empty repository. Upload this folder's contents to it
   (GitHub web page: "Add file" > "Upload files"; keep `app`, `static`, `Dockerfile`, `requirements.txt`).
2. Go to https://render.com, sign up, click New > Web Service, connect the GitHub repository.
3. Runtime: **Docker** (Render finds the Dockerfile). Instance type: Free to try, or Starter if you need to keep data.
4. Click Create Web Service. After the build, Render gives you a URL like `https://tone-transfer.onrender.com`.
5. To keep the database across restarts: use a paid instance, add a Disk (mount path `/data`).
   Free instances reset their disk on restart and sleep when idle (first load is slow).

## Alternative: Fly.io (free-ish, keeps data with a volume)
```
fly launch --no-deploy        # accept the Dockerfile; set internal port 8000
fly volumes create data --size 1
# in fly.toml add:  [mounts]  source = "data"  destination = "/data"
fly deploy
```

## Forced alignment (Montreal Forced Aligner)
Without MFA the app uses equal time slices and says so in the result note. With MFA it aligns each recording to the
kana you typed and uses the real mora boundaries. Alignments that do not match the voiced part are rejected automatically.
Set up locally (MFA only installs through conda):
```
micromamba create -n aligner -c conda-forge montreal-forced-aligner spacy sudachipy sudachidict-core
curl -L -o japanese_mfa.zip https://github.com/MontrealCorpusTools/mfa-models/releases/download/acoustic-japanese_mfa-v3.0.0/japanese_mfa.zip
export MFA_BIN=$(micromamba run -n aligner which mfa)
export MFA_ACOUSTIC_MODEL=$PWD/japanese_mfa.zip
uvicorn app.main:app
```
Each comparison takes about 15 s with MFA (measured on one machine; startup dominates). For hosting use `Dockerfile.mfa`
(untested) on an instance with about 2 GB RAM; the free tiers are too small.

## Tone classifier (acoustic mode)
`app/tone_model.py` classifies each mora as T1-T4 from its time-normalised pitch contour, its height in the speaker's range,
and (in continuous speech only) the pitch change to its neighbours. The shipped `app/models/tone_clf.json` is a
SYNTHETIC PLACEHOLDER trained on generated Chao-style contours (`scripts/train_synthetic.py`). It is not evidence about real
speech. To train on real Mandarin speech, follow the steps at the top of `scripts/train_aishell3.py` (AISHELL-3 + MFA).
Delete or replace the JSON to change the model; if it is missing the app falls back to the hand-set contour rules.

## Known limits
- Without MFA, mora boundaries are equal time slices. With MFA they come from `japanese_mfa`, checked on a few synthetic words only.
- Acoustic tone thresholds are hand-set, not learned from a Mandarin corpus.
- Single accentual phrase, Tokyo Japanese, one word per recording (5 MB, 5 s, .wav/.m4a for uploads).
- No login: `/api/history` and the CSV are public once deployed. Add auth before sharing the link widely.
