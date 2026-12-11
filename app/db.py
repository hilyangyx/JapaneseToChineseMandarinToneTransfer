"""SQLite storage. Stores analysis results only, never audio."""
import csv
import io
import json
import os
import sqlite3

DB_PATH = os.environ.get("DB_PATH", "data/tone.db")


def conn():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS comparisons(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT DEFAULT CURRENT_TIMESTAMP,
        word TEXT, accent INTEGER, method TEXT, basis TEXT, threshold REAL,
        n_morae INTEGER, hits INTEGER, result_json TEXT)""")
    return c


def save(word, accent, method, basis, thr, n, hits, result: dict):
    c = conn()
    with c:
        cur = c.execute("INSERT INTO comparisons(word,accent,method,basis,threshold,n_morae,hits,result_json) "
                        "VALUES(?,?,?,?,?,?,?,?)", (word, accent, method, basis, thr, n, hits, json.dumps(result)))
    rid = cur.lastrowid
    c.close()
    return rid


def history(limit=50):
    c = conn()
    rows = [dict(r) for r in c.execute(
        "SELECT id,created,word,accent,method,basis,threshold,n_morae,hits FROM comparisons ORDER BY id DESC LIMIT ?",
        (limit,))]
    c.close()
    return rows


def export_csv() -> str:
    """One row per mora: tone sequences and match flags (UC3 researcher export)."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "created", "word", "method", "basis", "mora_index", "ref_hl", "ref_tone",
                "learner_hl", "learner_tone", "match"])
    c = conn()
    for r in c.execute("SELECT * FROM comparisons ORDER BY id"):
        d = json.loads(r["result_json"])
        for i in range(r["n_morae"]):
            w.writerow([r["id"], r["created"], r["word"], r["method"], r["basis"], i,
                        d["reference"]["hl"][i], d["reference"]["tone"][i],
                        d["learner"]["hl"][i], d["learner"]["tone"][i], int(d["same"][i])])
    c.close()
    return out.getvalue()
