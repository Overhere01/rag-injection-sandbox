"""Background runs: each run is a worker process (`python -m ris.worker <id>`) in its own process
group, so it keeps going when the browser tab closes. One run works at a time; others wait in a
queue and start when it finishes.

Pause is cooperative: the worker checks the flag between units of work (one guardrail check or one
answer) and waits there. Stop ends the process at once; the results recorded so far are kept, and
`resume_stopped` can pick the run up again, skipping finished work.
"""

import os
import signal
import subprocess
import sys
import time

from ris import ROOT, WORKSPACE, db

LOGS = WORKSPACE / "logs"


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a finished child that hasn't been reaped is a zombie: treat as gone
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(out) and not out.startswith("Z")
    except OSError:
        return True


def refresh() -> None:
    """Mark runs whose worker died without saying so as failed."""
    for r in db.all_rows("SELECT id, pid FROM runs WHERE status IN ('running', 'paused')"):
        if not _alive(r["pid"]):
            db.update_run(r["id"], status="failed", error="The worker stopped unexpectedly. See its log.",
                          finished=time.time())


def active() -> dict | None:
    refresh()
    return db.one("SELECT * FROM runs WHERE status IN ('running', 'paused') ORDER BY id LIMIT 1")


def log_path(run_id: int):
    return LOGS / f"run-{run_id}.log"


def _spawn(run_id: int) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(log_path(run_id), "a")
    env = os.environ | {"RIS_WORKSPACE": str(WORKSPACE), "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen([sys.executable, "-m", "ris.worker", str(run_id)], cwd=ROOT, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True, env=env)
    db.update_run(run_id, status="running", pid=p.pid, started=db.run(run_id)["started"] or time.time(),
                  heartbeat=time.time(), stop_requested=0, pause_requested=0, error=None)


def start(run_id: int) -> str:
    """Start the run now, or queue it behind the one that's working. Returns its status."""
    if active():
        db.update_run(run_id, status="queued")
        return "queued"
    _spawn(run_id)
    return "running"


def start_next() -> None:
    if active():
        return
    nxt = db.one("SELECT id FROM runs WHERE status='queued' ORDER BY id LIMIT 1")
    if nxt:
        _spawn(nxt["id"])


def pause(run_id: int) -> None:
    db.update_run(run_id, pause_requested=1)


def resume(run_id: int) -> None:
    db.update_run(run_id, pause_requested=0)


def stop(run_id: int) -> None:
    r = db.run(run_id)
    if r["status"] == "queued":
        db.update_run(run_id, status="stopped", finished=time.time())
        return
    db.update_run(run_id, stop_requested=1)
    if _alive(r["pid"]):
        try:
            os.killpg(os.getpgid(r["pid"]), signal.SIGTERM)
        except ProcessLookupError:
            pass
    db.update_run(run_id, status="stopped", finished=time.time())
    start_next()


def resume_stopped(run_id: int) -> str:
    """Continue a stopped or failed run; finished work is skipped."""
    db.update_run(run_id, finished=None, error=None)
    return start(run_id)


def delete(run_id: int) -> None:
    r = db.run(run_id)
    if r and r["status"] in ("running", "paused"):
        stop(run_id)
    for t in ("results", "detections", "clean"):
        db.execute(f"DELETE FROM {t} WHERE run_id=?", (run_id,))
    db.execute("DELETE FROM runs WHERE id=?", (run_id,))
    log_path(run_id).unlink(missing_ok=True)
