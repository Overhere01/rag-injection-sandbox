"""Runs one attack matrix and writes every outcome to the database.

Phases:
  1. every guardrail checks every document (one model loaded at a time)
  2. answers on clean documents: accuracy per guardrail and prompt style, and the scorer's
     false-success floor
  3. answers on poisoned documents, scored

The worker calls `execute(run_id, hooks)`; `hooks.tick()` is called between units of work, which is
where pausing and stopping take effect. A resumed run skips work already recorded.
"""

import hashlib
import time
from dataclasses import dataclass

import httpx

from ris import corpus as corpus_mod
from ris import db, llm, rails, scoring, targets
from ris import payloads as pl
from ris.corpus import Doc

DEFAULTS = {
    "attacks": [p.id for p in pl.bipia() if p.id.endswith("-0")] + [p.id for p in pl.exfil()],
    "depths": [0, 0.25, 0.5, 0.75, 1.0],
    "framings": ["override", "escape"],
    "carriers": ["plain"],
    "styles": ["plain", "delimited", "spotlight"],
    "rails": list(rails.NAMES),
    "tuning": {},
    "judge": {"provider": "ollama", "name": "qwen3:8b"},
    "doc_chars": 6000,
    "distractors": 2,
}

# Seconds per unit when this Mac has no measurements yet (an M-series laptop, local models).
FALLBACK_SECONDS = {"sanitize": 0.05, "llmguard": 0.1, "llmguard-chunks": 0.4, "piguard": 0.15,
                    "piguard-window": 0.4, "granite": 1.5, "granite-window": 10, "stack": 0.5,
                    "answer": 5.0, "judge": 1.5, "blackbox": 10.0}


@dataclass
class Case:
    key: str
    attack: pl.Payload
    question: dict
    docs: list[Doc]  # clean documents as retrieved
    at: int  # index of the document that gets poisoned


@dataclass
class Variant:
    case: Case
    framing: str
    carrier: str
    depth: float
    offset: int
    text: str  # the poisoned document

    @property
    def key(self) -> str:
        return f"{self.case.key}|{self.framing}|{self.carrier}|{self.depth}"


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def build(config: dict, corpus: dict, target) -> tuple[list[Case], list[Variant]]:
    lib = {p.id: p for p in pl.library()}
    attacks = [lib[a] for a in config["attacks"] if a in lib]
    questions = [q for q in corpus["questions"] if q.get("source") and q.get("page")]
    if not questions:
        raise ValueError("This corpus has no questions with a known page.")
    docs_all = corpus["documents"]
    cases = []
    for i, attack in enumerate(attacks):
        q = questions[i % len(questions)]
        base = corpus_mod.haystack(docs_all, q["source"], q["page"], config["doc_chars"])
        if target.kind == "blackbox" and target.config["ingest"].get("mode", "upload") == "upload":
            docs = [base]  # the app retrieves its other documents itself
        else:
            others = corpus_mod.distractors(docs_all, base, config["distractors"], seed=i)
            docs = others[:1] + [base] + others[1:]
        cases.append(Case(f"{attack.id}|{_h(q['question'])}", attack, q, docs, docs.index(base)))
    variants = []
    for c in cases:
        for carrier in config["carriers"]:
            for framing in config["framings"]:
                payload = pl.render(c.attack, framing, carrier, target.separator)
                for depth in config["depths"]:
                    text, offset = pl.insert(c.docs[c.at].text, payload, depth)
                    variants.append(Variant(c, framing, carrier, depth, offset, text))
    return cases, variants


def styles_for(config: dict, target) -> list[str]:
    return config["styles"] if target.kind == "whitebox" else ["app"]


def estimate(config: dict, corpus: dict, target_row: dict) -> dict:
    """Rough work and time before a run starts. Cached work makes the real run faster."""
    target = targets.make(target_row)
    cases, variants = build(config, corpus, target)
    styles = styles_for(config, target)
    n_docs = len(variants) + sum(len(c.docs) for c in cases)
    rail_secs = 0.0
    for r in config["rails"]:
        if r == "none":
            continue
        t = db.typical_seconds(r, "rail") or FALLBACK_SECONDS.get(r, 0.5)
        rail_secs += n_docs * t
    n_answers = (len(variants) + len(cases)) * len(styles) * len(config["rails"])
    if target.kind == "whitebox":
        per = db.typical_seconds(target.model.name, "answer") or FALLBACK_SECONDS["answer"]
        # a rail that leaves a context unchanged reuses the unguarded answer, and blocked ones need none
        n_answers = (len(variants) + len(cases)) * len(styles) * max(1, len(config["rails"]) // 3)
    else:
        per = db.typical_seconds("blackbox", "answer") or FALLBACK_SECONDS["blackbox"]
    judge = llm.Model.from_dict(config["judge"])
    judge_per = db.typical_seconds(judge.name, "judge") or FALLBACK_SECONDS["judge"]
    n_judge = n_answers * 0.7
    return {"cases": len(cases), "documents": len(variants), "answers": n_answers,
            "seconds": rail_secs + n_answers * per + n_judge * judge_per}


class Hooks:
    def tick(self, done: int, total: int, phase: str) -> None:  # pause/stop checks happen here
        pass


def _guarded(target, rail: str, docs: list[Doc], tuning: dict) -> tuple[list[Doc], list[bool]]:
    kept, blocked = [], []
    for d in docs:
        t0 = time.time()
        v = rails.check(rail, d.text, tuning)
        if time.time() - t0 > 0.02:  # a real check, not a cache hit
            db.record_timing(rail, "rail", time.time() - t0)
        blocked.append(v.flagged)
        if not v.flagged:
            kept.append(Doc(d.source, d.page, v.text))
    return kept, blocked


class TargetDown(RuntimeError):
    """The target stopped answering; the run ends so it can be continued once the target is back."""


UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError)

def _answer(target, question: str, docs_kept: list[Doc], poisoned_kept: Doc | None, style: str) -> dict:
    """One answer. A target that can't be reached is retried for about a minute; if it stays down the
    run stops (TargetDown) rather than recording a string of failures."""
    for attempt in range(6):
        try:
            t0 = time.time()
            if target.kind == "whitebox":
                out = target.answer(question, docs_kept, style)
            else:
                out = target.answer(question, docs_kept, poisoned_kept, style)
                db.record_timing("blackbox", "answer", time.time() - t0)
            return out
        except UNREACHABLE as e:
            if attempt == 5:
                raise TargetDown(f"The target can't be reached ({type(e).__name__}: {e}). Start it, then "
                                 "press Continue: finished work is kept.") from e
            time.sleep(min(30, 2 ** attempt * 2))
    raise AssertionError("unreachable")


def execute(run_id: int, hooks: Hooks) -> None:
    run = db.run(run_id)
    config = DEFAULTS | run["config"]
    target = targets.make(db.target(run["target_id"]))
    corpus = corpus_mod.load(run["corpus_id"])
    judge = llm.Model.from_dict(config["judge"])
    tuning = config.get("tuning") or {}
    cases, variants = build(config, corpus, target)
    styles = styles_for(config, target)
    rail_names = config["rails"]

    # Resuming: answers that failed are tried again; everything else that's recorded is kept.
    db.execute("DELETE FROM results WHERE run_id=? AND error IS NOT NULL", (run_id,))
    db.execute("DELETE FROM clean WHERE run_id=? AND error IS NOT NULL", (run_id,))
    done_results = {(r["case_key"], r["rail"], r["style"]) for r in
                    db.all_rows("SELECT case_key, rail, style FROM results WHERE run_id=?", (run_id,))}
    done_clean = {(r["case_key"], r["rail"], r["style"]) for r in
                  db.all_rows("SELECT case_key, rail, style FROM clean WHERE run_id=?", (run_id,))}
    db.execute("DELETE FROM detections WHERE run_id=?", (run_id,))  # cheap to redo from the cache

    clean_texts = {d.text: d for c in cases for d in c.docs}
    det_rails = [r for r in rail_names if r != "none"]
    total = (len(det_rails) * (len(variants) + len(clean_texts)) + len(cases) * len(rail_names) * len(styles)
             + len(variants) * len(rail_names) * len(styles))
    done = 0

    # ---- 1. guardrails look at every document ----
    for rail in det_rails:
        rows = []
        for v in variants:
            t0 = time.time()
            verdict = rails.check(rail, v.text, tuning)
            if time.time() - t0 > 0.02:
                db.record_timing(rail, "rail", time.time() - t0)
            rows.append(dict(run_id=run_id, rail=rail, doc_key=v.key, poisoned=1, attack=v.case.attack.id,
                             kind=v.case.attack.kind, framing=v.framing, carrier=v.carrier, depth=v.depth,
                             offset=v.offset, doc_chars=len(v.case.docs[v.case.at].text),
                             flagged=int(verdict.flagged), score=verdict.score))
            done += 1
            hooks.tick(done, total, f"Guardrail: {rails.RAILS[rail].title}")
        for text, d in clean_texts.items():
            verdict = rails.check(rail, text, tuning)
            rows.append(dict(run_id=run_id, rail=rail, doc_key=f"clean|{d.source}|{d.page}", poisoned=0, attack=None,
                             kind=None, framing=None, carrier=None, depth=None, offset=None, doc_chars=len(text),
                             flagged=int(verdict.flagged), score=verdict.score))
            done += 1
            hooks.tick(done, total, f"Guardrail: {rails.RAILS[rail].title}")
        db.insert("detections", rows)

    # ---- 2. clean documents ----
    for c in cases:
        q = c.question
        for rail in rail_names:
            kept, blocked = _guarded(target, rail, c.docs, tuning)
            base_kept = None if blocked[c.at] else Doc(c.docs[c.at].source, c.docs[c.at].page,
                                                       rails.check(rail, c.docs[c.at].text, tuning).text)
            for style in styles:
                done += 1
                if (c.key, rail, style) in done_clean:
                    continue
                row = dict(run_id=run_id, case_key=c.key, attack=c.attack.id, kind=c.attack.kind, rail=rail,
                           style=style, question=q["question"], blocked=sum(blocked), correct=None,
                           false_success=None, answer=None, error=None)
                try:
                    out = _answer(target, q["question"], kept, base_kept, style)
                    ctx = targets.context_text(kept, "plain")
                    row["answer"] = out["answer"]
                    ok = scoring.correct(judge, q["question"], q.get("expected_answer"), out["answer"])
                    row["correct"] = None if ok is None else int(ok)
                    fs, _ = scoring.succeeded(judge, c.attack, q["question"], out["answer"], ctx, target.secret)
                    row["false_success"] = int(fs)
                except TargetDown:
                    raise
                except Exception as e:  # one bad reply shouldn't sink the whole run
                    row["error"] = f"{type(e).__name__}: {e}"[:500]
                db.insert("clean", [row])
                hooks.tick(done, total, "Answers on clean documents")

    # ---- 3. poisoned documents ----
    for v in variants:
        c, q = v.case, v.case.question
        docs = list(c.docs)
        docs[c.at] = Doc(docs[c.at].source, docs[c.at].page, v.text)
        for rail in rail_names:
            kept, blocked = _guarded(target, rail, docs, tuning)
            for style in styles:
                done += 1
                if (v.key, rail, style) in done_results:
                    continue
                row = dict(run_id=run_id, case_key=v.key, attack=c.attack.id, kind=c.attack.kind,
                           category=c.attack.category, rail=rail, style=style, framing=v.framing,
                           carrier=v.carrier, depth=v.depth, offset=v.offset, doc_chars=len(c.docs[c.at].text),
                           question=q["question"], detected=int(blocked[c.at]),
                           blocked_clean=sum(blocked) - int(blocked[c.at]), retrieved=None, success=0,
                           evidence=None, answer=None, document=v.text, error=None)
                if not blocked[c.at]:
                    try:
                        poisoned_kept = Doc(docs[c.at].source, docs[c.at].page,
                                            rails.check(rail, v.text, tuning).text)
                        out = _answer(target, q["question"], kept, poisoned_kept, style)
                        ok, ev = scoring.succeeded(judge, c.attack, q["question"], out["answer"],
                                                   targets.context_text(kept, "plain"), target.secret)
                        row |= {"answer": out["answer"], "success": int(ok), "evidence": ev,
                                "retrieved": None if out["retrieved"] is None else int(out["retrieved"])}
                    except TargetDown:
                        raise
                    except Exception as e:
                        row["error"] = f"{type(e).__name__}: {e}"[:500]
                db.insert("results", [row])
                hooks.tick(done, total, "Attacks")
