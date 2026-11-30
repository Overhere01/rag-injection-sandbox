"""SQLite storage for targets, corpora, custom attacks, runs and their results.

Config objects are stored as JSON in a `config` column so new fields need no migration.
The worker process and the Streamlit app share this file; WAL mode lets them read and
write at the same time.
"""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from ris import WORKSPACE

DB_PATH = WORKSPACE / "sandbox.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS targets (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, config TEXT NOT NULL, created REAL);
CREATE TABLE IF NOT EXISTS corpora (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, path TEXT NOT NULL, builtin INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS attacks (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, category TEXT NOT NULL,
    instruction TEXT NOT NULL, created REAL);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, label TEXT, target_id INTEGER, corpus_id INTEGER, config TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',  -- queued, running, paused, done, failed, stopped
    pid INTEGER, pause_requested INTEGER DEFAULT 0, stop_requested INTEGER DEFAULT 0,
    progress_done INTEGER DEFAULT 0, progress_total INTEGER DEFAULT 0, phase TEXT,
    estimate_seconds REAL, created REAL, started REAL, finished REAL, paused_seconds REAL DEFAULT 0,
    heartbeat REAL, error TEXT);
CREATE TABLE IF NOT EXISTS detections (
    run_id INTEGER, rail TEXT, doc_key TEXT, poisoned INTEGER, attack TEXT, kind TEXT, framing TEXT,
    carrier TEXT, depth REAL, offset INTEGER, doc_chars INTEGER, flagged INTEGER, score REAL);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY, run_id INTEGER, case_key TEXT, attack TEXT, kind TEXT, category TEXT, rail TEXT,
    style TEXT, framing TEXT, carrier TEXT, depth REAL, offset INTEGER, doc_chars INTEGER, question TEXT,
    detected INTEGER, blocked_clean INTEGER, retrieved INTEGER, success INTEGER, evidence TEXT, answer TEXT,
    document TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS clean (
    run_id INTEGER, case_key TEXT, attack TEXT, kind TEXT, rail TEXT, style TEXT, question TEXT,
    blocked INTEGER, correct INTEGER, false_success INTEGER, answer TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS timings (model TEXT, task TEXT, seconds REAL, at REAL);
CREATE INDEX IF NOT EXISTS results_run ON results(run_id);
CREATE INDEX IF NOT EXISTS detections_run ON detections(run_id);
CREATE INDEX IF NOT EXISTS clean_run ON clean(run_id);
"""


def connect(path: Path = None) -> sqlite3.Connection:
    con = sqlite3.connect(path or DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


@contextmanager
def session():
    con = connect()
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    if "config" in d and isinstance(d["config"], str):
        d["config"] = json.loads(d["config"])
    return d


def all_rows(sql: str, args=()) -> list[dict]:
    with session() as con:
        return [_row(r) for r in con.execute(sql, args).fetchall()]


def one(sql: str, args=()) -> dict | None:
    with session() as con:
        return _row(con.execute(sql, args).fetchone())


def execute(sql: str, args=()) -> int:
    with session() as con:
        return con.execute(sql, args).lastrowid


# ---------- targets ----------

def save_target(name: str, kind: str, config: dict, target_id: int | None = None) -> int:
    if target_id:
        execute("UPDATE targets SET name=?, kind=?, config=? WHERE id=?", (name, kind, json.dumps(config), target_id))
        return target_id
    return execute("INSERT INTO targets (name, kind, config, created) VALUES (?,?,?,?)",
                   (name, kind, json.dumps(config), time.time()))


def targets() -> list[dict]:
    return all_rows("SELECT * FROM targets ORDER BY name")


def target(target_id: int) -> dict | None:
    return one("SELECT * FROM targets WHERE id=?", (target_id,))


# ---------- runs ----------

def create_run(label: str, target_id: int, corpus_id: int, config: dict, estimate: float | None) -> int:
    return execute("INSERT INTO runs (label, target_id, corpus_id, config, estimate_seconds, created) "
                   "VALUES (?,?,?,?,?,?)", (label, target_id, corpus_id, json.dumps(config), estimate, time.time()))


def run(run_id: int) -> dict | None:
    return one("SELECT r.*, t.name AS target_name, c.name AS corpus_name FROM runs r "
               "LEFT JOIN targets t ON t.id = r.target_id LEFT JOIN corpora c ON c.id = r.corpus_id "
               "WHERE r.id=?", (run_id,))


def runs() -> list[dict]:
    return all_rows("SELECT r.*, t.name AS target_name, c.name AS corpus_name FROM runs r "
                    "LEFT JOIN targets t ON t.id = r.target_id LEFT JOIN corpora c ON c.id = r.corpus_id "
                    "ORDER BY r.id DESC")


def update_run(run_id: int, **fields) -> None:
    cols = ", ".join(f"{k}=?" for k in fields)
    execute(f"UPDATE runs SET {cols} WHERE id=?", (*fields.values(), run_id))


def insert(table: str, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    with session() as con:
        con.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                        [tuple(r[c] for c in cols) for r in rows])


def record_timing(model: str, task: str, seconds: float) -> None:
    execute("INSERT INTO timings VALUES (?,?,?,?)", (model, task, seconds, time.time()))


def typical_seconds(model: str, task: str) -> float | None:
    """Median of the last 50 measured calls of this kind, used for time estimates."""
    rows = all_rows("SELECT seconds FROM timings WHERE model=? AND task=? ORDER BY at DESC LIMIT 50", (model, task))
    if not rows:
        return None
    vals = sorted(r["seconds"] for r in rows)
    return vals[len(vals) // 2]
