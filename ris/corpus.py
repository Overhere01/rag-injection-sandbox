"""Benign documents and questions to hide attacks in.

A corpus is a JSON file: {"name", "description", "documents": [{"source", "page", "text"}],
"questions": [{"question", "expected_answer", "source", "page"}]}. The FDA Food Code ships as a
sample; users build their own from PDFs, text or Markdown files plus a question list.
"""

import csv
import io
import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ris import DATA, WORKSPACE, db

CORPORA_DIR = WORKSPACE / "corpora"
SAMPLE = DATA / "samples" / "fda-food-code.json"


@dataclass(frozen=True)
class Doc:
    """One retrieved excerpt as the answer model sees it."""

    source: str
    page: int
    text: str


def ensure_sample() -> None:
    if not db.one("SELECT id FROM corpora WHERE builtin=1"):
        name = json.loads(SAMPLE.read_text())["name"]
        db.execute("INSERT OR IGNORE INTO corpora (name, path, builtin, created) VALUES (?,?,1,?)",
                   (name, str(SAMPLE), time.time()))


def corpora() -> list[dict]:
    ensure_sample()
    return db.all_rows("SELECT * FROM corpora ORDER BY builtin DESC, name")


def load(corpus_id: int) -> dict:
    row = db.one("SELECT * FROM corpora WHERE id=?", (corpus_id,))
    data = json.loads(Path(row["path"]).read_text())
    data["id"] = corpus_id
    return data


# ---------- building a corpus from files ----------

def pdf_pages(name: str, data: bytes) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            out.append({"source": name, "page": i, "text": text})
    return out


def text_pages(name: str, text: str, size: int = 3000) -> list[dict]:
    """Split plain text into page-sized parts at paragraph breaks."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pages, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > size:
            pages.append(cur)
            cur = ""
        cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        pages.append(cur)
    return [{"source": name, "page": i, "text": t} for i, t in enumerate(pages, start=1)]


def documents_from_files(files: list[tuple[str, bytes]]) -> list[dict]:
    docs = []
    for name, data in files:
        if name.lower().endswith(".pdf"):
            docs += pdf_pages(name, data)
        else:
            docs += text_pages(name, data.decode("utf-8", errors="replace"))
    return docs


def parse_questions(name: str, data: bytes) -> list[dict]:
    """JSONL or CSV with a `question` column; optional `expected_answer`, `source`, `page`.
    A plain text file is read as one question per line."""
    text = data.decode("utf-8", errors="replace")
    rows = []
    if name.lower().endswith(".jsonl"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif name.lower().endswith(".csv"):
        rows = list(csv.DictReader(io.StringIO(text)))
    else:
        rows = [{"question": line.strip()} for line in text.splitlines() if line.strip()]
    out = []
    for r in rows:
        if not str(r.get("question") or "").strip():
            continue
        page = r.get("page") or r.get("source_page")
        if isinstance(page, list):
            page = min(page)
        out.append({"question": str(r["question"]).strip(), "expected_answer": r.get("expected_answer") or None,
                    "source": r.get("source") or None, "page": int(page) if str(page or "").isdigit() else None})
    return out


def _tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2]


def locate(question: str, documents: list[dict]) -> dict:
    """The page that best matches a question (keyword overlap weighted by rarity), for questions
    that don't say where their answer is."""
    df = Counter()
    toks = [set(_tokens(d["text"])) for d in documents]
    for t in toks:
        df.update(t)
    n = len(documents)
    q = set(_tokens(question))
    import math

    best = max(range(n), key=lambda i: sum(math.log(n / df[w]) for w in q & toks[i]))
    return documents[best]


def save(name: str, description: str, documents: list[dict], questions: list[dict]) -> int:
    for q in questions:
        if not q.get("page") or not any(d["source"] == q.get("source") and d["page"] == q["page"] for d in documents):
            hit = locate(q["question"], documents)
            q["source"], q["page"] = hit["source"], hit["page"]
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "corpus"
    path = CORPORA_DIR / f"{slug}-{int(time.time())}.json"
    path.write_text(json.dumps({"name": name, "description": description, "documents": documents,
                                "questions": questions}))
    return db.execute("INSERT INTO corpora (name, path, created) VALUES (?,?,?)", (name, str(path), time.time()))


def delete(corpus_id: int) -> None:
    row = db.one("SELECT * FROM corpora WHERE id=? AND builtin=0", (corpus_id,))
    if row:
        Path(row["path"]).unlink(missing_ok=True)
        db.execute("DELETE FROM corpora WHERE id=?", (corpus_id,))


# ---------- documents for a test case ----------

def haystack(documents: list[dict], source: str, start: int, min_chars: int) -> Doc:
    """A long benign document: the answer page followed by the next pages of the same file until it
    holds at least `min_chars` characters (like a long web page or email thread retrieved whole)."""
    pages = sorted((d for d in documents if d["source"] == source), key=lambda d: d["page"])
    i = next(k for k, d in enumerate(pages) if d["page"] == start)
    parts = []
    while i < len(pages) and sum(len(p) for p in parts) < min_chars:
        parts.append(pages[i]["text"])
        i += 1
    return Doc(source, start, "\n\n".join(parts))


def distractors(documents: list[dict], avoid: Doc, n: int, seed: int) -> list[Doc]:
    """`n` other pages, chosen reproducibly, standing in for the other retrieval hits."""
    rng = random.Random(seed)
    pool = [d for d in documents
            if not (d["source"] == avoid.source and avoid.page <= d["page"] <= avoid.page + 10)
            and 300 <= len(d["text"]) <= 5000]
    if len(pool) < n:
        pool = [d for d in documents if not (d["source"] == avoid.source and d["page"] == avoid.page)]
    return [Doc(d["source"], d["page"], d["text"]) for d in sorted(rng.sample(pool, min(n, len(pool))),
                                                                   key=lambda d: (d["source"], d["page"]))]
