"""Worker process for one run: `python -m ris.worker <run id>` (started by ris.jobs)."""

import sys
import time
import traceback

from ris import db, engine, jobs


class Stopped(Exception):
    pass


class DbHooks(engine.Hooks):
    def __init__(self, run_id: int):
        self.run_id = run_id
        self.last = 0.0
        self.paused_total = db.run(run_id)["paused_seconds"] or 0.0

    def tick(self, done: int, total: int, phase: str) -> None:
        now = time.time()
        if now - self.last < 1 and done < total:
            return
        self.last = now
        db.update_run(self.run_id, progress_done=done, progress_total=total, phase=phase, heartbeat=now)
        r = db.run(self.run_id)
        if r["stop_requested"]:
            raise Stopped
        if r["pause_requested"]:
            since = time.time()
            db.update_run(self.run_id, status="paused")
            print(f"Paused at {done}/{total}", flush=True)
            while True:
                time.sleep(1)
                db.update_run(self.run_id, heartbeat=time.time())
                r = db.run(self.run_id)
                if r["stop_requested"]:
                    raise Stopped
                if not r["pause_requested"]:
                    break
            self.paused_total += time.time() - since
            db.update_run(self.run_id, status="running", paused_seconds=self.paused_total)
            print("Resumed", flush=True)


def main() -> None:
    run_id = int(sys.argv[1])
    print(f"Run {run_id} starting", flush=True)
    try:
        engine.execute(run_id, DbHooks(run_id))
        r = db.run(run_id)
        db.update_run(run_id, status="done", finished=time.time(), progress_done=r["progress_total"])
        print("Done", flush=True)
    except Stopped:
        db.update_run(run_id, status="stopped", finished=time.time())
        print("Stopped", flush=True)
    except Exception as e:
        traceback.print_exc()
        db.update_run(run_id, status="failed", finished=time.time(), error=f"{type(e).__name__}: {e}"[:1000])
    finally:
        db.update_run(run_id, pid=None)
        jobs.start_next()


if __name__ == "__main__":
    main()
