"""Background indexing jobs for uploads.

Parsing and embedding a large upload can take a minute or more, so POST /api/documents
returns at once with a job id, a small thread pool does the work, and the UI polls
GET /api/documents/jobs/{id} for per-file progress.

With a persistent StateDB (STATE_DB set), jobs survive restarts: each upload is spooled to
disk next to the database and its job row is updated as every file finishes. On startup,
recover() re-queues unfinished jobs and skips the files that were already indexed. A job
interrupted MAX_ATTEMPTS times is given up with a clear error instead of crash-looping.
Re-indexing a file is idempotent (same name, same content), so a crash between indexing a
file and recording it only costs a repeat embedding. Files only reach the library once
they are indexed (rag_chatbot/library.py), so an interrupted upload never leaves a
half-built document behind.

Without STATE_DB, jobs are in memory only, as before: a restart forgets them.
"""

from __future__ import annotations

import functools
import json
import logging
import secrets
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from rag_chatbot.library import DocumentLibrary

from .observability import request_id
from .state import StateDB

log = logging.getLogger("server.jobs")

MAX_ATTEMPTS = 3
INTERRUPTED = "indexing was interrupted by a server restart; please upload it again"


@dataclass
class FileProgress:
    name: str              # the uploaded file (a ZIP is one entry)
    state: str = "queued"  # queued | indexing | done
    current: str = ""      # document being indexed (differs from name inside a ZIP)
    done: int = 0          # chunks of `current` embedded so far
    total: int = 0         # chunks in `current` (0 until it has been parsed)
    results: list[dict] = field(default_factory=list)  # this file's results, once done

    def to_dict(self) -> dict:
        return {"name": self.name, "state": self.state, "current": self.current,
                "done": self.done, "total": self.total}


@dataclass
class Job:
    id: str
    owner: str
    files: list[FileProgress]
    results: list[dict] = field(default_factory=list)
    state: str = "running"  # running | done (the API's view; the DB also has "queued")
    finished_at: float = 0.0  # wall clock, so it means the same after a restart
    who: str = ""
    trace: str = ""  # request id of the upload, carried into the worker's log lines

    def to_dict(self) -> dict:
        return {"id": self.id, "state": self.state,
                "files": [f.to_dict() for f in self.files], "results": list(self.results)}

    def body(self) -> str:
        # Only finished files keep their results: a file interrupted mid-way is redone from
        # scratch, so its partial results must not be replayed next to the new ones.
        return json.dumps({"who": self.who, "trace": self.trace, "files": [
            {"name": f.name, "state": "done" if f.state == "done" else "queued",
             "results": f.results if f.state == "done" else []} for f in self.files]})


class JobManager:
    def __init__(self, workers: int = 2, max_active_per_owner: int = 3,
                 keep_seconds: float = 900, db: StateDB | None = None,
                 spool_dir: Path | None = None, max_attempts: int = MAX_ATTEMPTS):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="index")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.max_active_per_owner = max_active_per_owner
        self.keep_seconds = keep_seconds
        self.max_attempts = max_attempts
        self.db = db if db is not None and db.persistent else None
        self.spool = spool_dir or (Path(db.path).parent / "uploads" if self.db and db else None)

    # ------------------------------------------------------------------- queries
    def active(self, owner: str) -> list[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.owner == owner and j.state == "running"]

    def get(self, job_id: str, owner: str) -> Job | None:
        """The job, only for the account that started it."""
        with self._lock:
            job = self._jobs.get(job_id)
        return job if job and job.owner == owner else None

    # ------------------------------------------------------------------- submit
    def submit(self, owner: str, library: DocumentLibrary,
               uploads: list[tuple[str, bytes]], who: str = "") -> Job | None:
        """Queue the uploads. None if the owner already has too many jobs running."""
        self._prune()
        with self._lock:
            running = sum(1 for j in self._jobs.values()
                          if j.owner == owner and j.state == "running")
            if running >= self.max_active_per_owner:
                return None
            job = Job(secrets.token_urlsafe(12), owner, [FileProgress(n) for n, _ in uploads],
                      who=who, trace=request_id.get())
            self._jobs[job.id] = job
        if self.db and self.spool:
            folder = self.spool / job.id
            folder.mkdir(parents=True, exist_ok=True)
            for i, (_, data) in enumerate(uploads):
                (folder / str(i)).write_bytes(data)
            with self.db.tx() as db:
                db.execute("INSERT INTO jobs (id, owner, state, created, body) "
                           "VALUES (?, ?, 'queued', ?, ?)", (job.id, owner, time.time(),
                                                             job.body()))
        log.info("upload queued", extra={"fields": {"job": job.id, "files": len(uploads)}})
        self._pool.submit(self._run, job, lambda: library, uploads)
        return job

    # ---------------------------------------------------------------------- run
    def _run(self, job: Job, library_fn: Callable[[], DocumentLibrary],
             uploads: list[tuple[str, bytes]] | None) -> None:
        token = request_id.set(job.trace or f"job-{job.id[:8]}")
        started = time.monotonic()
        try:
            self._mark_running(job)
            library = library_fn()
            for i, fp in enumerate(job.files):
                if fp.state == "done":  # finished before a restart
                    continue
                if uploads:
                    data = uploads[i][1]
                else:  # resumed after a restart: read the spooled copy
                    assert self.spool is not None
                    data = (self.spool / job.id / str(i)).read_bytes()
                fp.state = "indexing"

                def on_file(doc: str, fp: FileProgress = fp) -> None:
                    fp.current, fp.done, fp.total = doc, 0, 0

                def on_embedded(done: int, total: int, fp: FileProgress = fp) -> None:
                    fp.done, fp.total = done, total

                for r in library.add(fp.name, data, on_file=on_file, on_embedded=on_embedded):
                    fp.results.append(r.to_dict())
                    job.results.append(r.to_dict())
                    log.info("upload by %s: %s %s %s", job.who, r.name, r.status, r.message)
                fp.state = "done"
                self._save(job)
        except Exception:  # library.add reports per-file errors; this is a bug guard
            log.exception("indexing job %s failed", job.id)
            job.results.append({"name": "upload", "status": "error",
                                "message": "indexing failed unexpectedly", "pages": 0,
                                "chunks": 0, "from_zip": ""})
        finally:
            self._finish(job)
            log.info("upload indexed", extra={"fields": {
                "job": job.id, "files": len(job.files),
                "errors": sum(r["status"] == "error" for r in job.results),
                "duration_s": round(time.monotonic() - started, 2)}})
            request_id.reset(token)

    def _finish(self, job: Job) -> None:
        for fp in job.files:
            fp.state = "done"
        job.finished_at = time.time()
        job.state = "done"
        if self.db:
            with self.db.tx() as db:
                db.execute("UPDATE jobs SET state = 'done', finished = ?, body = ? WHERE id = ?",
                           (job.finished_at, job.body(), job.id))
        if self.spool:
            shutil.rmtree(self.spool / job.id, ignore_errors=True)

    def _mark_running(self, job: Job) -> None:
        if self.db:
            with self.db.tx() as db:
                db.execute("UPDATE jobs SET state = 'running', attempts = attempts + 1 "
                           "WHERE id = ?", (job.id,))

    def _save(self, job: Job) -> None:
        if self.db:
            with self.db.tx() as db:
                db.execute("UPDATE jobs SET body = ? WHERE id = ?", (job.body(), job.id))

    # ------------------------------------------------------------------ recovery
    def recover(self, library_for_owner: Callable[[str], DocumentLibrary]) -> int:
        """After a restart: re-queue unfinished jobs (skipping files already indexed), give
        up on ones that keep failing, and reload recently finished ones so a UI that was
        polling across the restart still gets its results. Returns the number re-queued."""
        if not self.db:
            return 0
        self._prune()
        with self.db.tx() as db:
            rows = db.execute("SELECT * FROM jobs").fetchall()
        requeued = 0
        for row in rows:
            body = json.loads(row["body"])
            files = [FileProgress(f["name"], f["state"], results=f["results"])
                     for f in body["files"]]
            job = Job(row["id"], row["owner"], files,
                      results=[r for f in files if f.state == "done" for r in f.results],
                      who=body.get("who", ""), trace=body.get("trace", ""))
            if row["state"] == "done":
                job.state, job.finished_at = "done", row["finished"]
            elif (row["attempts"] >= self.max_attempts
                  or not (self.spool and (self.spool / job.id).is_dir())):
                for f in files:
                    if f.state != "done":
                        job.results.append({"name": f.name, "status": "error",
                                            "message": INTERRUPTED, "pages": 0, "chunks": 0,
                                            "from_zip": ""})
                log.warning("giving up on job %s after %d attempt(s)", job.id, row["attempts"])
                self._finish(job)
            else:
                log.info("resuming job %s (%d of %d file(s) left)", job.id,
                         sum(f.state != "done" for f in files), len(files))
                requeued += 1
                self._pool.submit(self._run, job,
                                  functools.partial(library_for_owner, job.owner), None)
            with self._lock:
                self._jobs[job.id] = job
        if self.spool and self.spool.is_dir():  # spool folders with no job row: abandoned
            known = {r["id"] for r in rows}
            for folder in self.spool.iterdir():
                if folder.name not in known:
                    shutil.rmtree(folder, ignore_errors=True)
        return requeued

    def _prune(self) -> None:
        cutoff = time.time() - self.keep_seconds
        with self._lock:
            for job_id in [j.id for j in self._jobs.values()
                           if j.state == "done" and j.finished_at < cutoff]:
                del self._jobs[job_id]
        if self.db:
            with self.db.tx() as db:
                db.execute("DELETE FROM jobs WHERE state = 'done' AND finished < ?", (cutoff,))

    def shutdown(self) -> None:
        """Stop taking work. Queued jobs stay in the database and resume on next start."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def wait(self, job: Job, timeout: float = 30) -> Job:
        """Block until the job finishes (tests and scripts)."""
        end = time.monotonic() + timeout
        while job.state != "done" and time.monotonic() < end:
            time.sleep(0.02)
        return job
