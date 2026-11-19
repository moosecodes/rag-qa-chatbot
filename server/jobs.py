"""Background indexing jobs for uploads.

Parsing and embedding a large upload can take a minute or more, so POST /api/documents
returns at once with a job id, a small thread pool does the work, and the UI polls
GET /api/documents/jobs/{id} for per-file progress. Jobs live in memory (like the rate
limiters): a restart forgets them, and an upload interrupted by a restart is simply not
in the library, since files are only saved once they are indexed.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from rag_chatbot.library import DocumentLibrary

log = logging.getLogger("server")


@dataclass
class FileProgress:
    name: str              # the uploaded file (a ZIP is one entry)
    state: str = "queued"  # queued | indexing | done
    current: str = ""      # document being indexed (differs from name inside a ZIP)
    done: int = 0          # chunks of `current` embedded so far
    total: int = 0         # chunks in `current` (0 until it has been parsed)

    def to_dict(self) -> dict:
        return {"name": self.name, "state": self.state, "current": self.current,
                "done": self.done, "total": self.total}


@dataclass
class Job:
    id: str
    owner: str
    files: list[FileProgress]
    results: list[dict] = field(default_factory=list)
    state: str = "running"  # running | done
    finished_at: float = 0.0

    def to_dict(self) -> dict:
        return {"id": self.id, "state": self.state,
                "files": [f.to_dict() for f in self.files], "results": list(self.results)}


class JobManager:
    def __init__(self, workers: int = 2, max_active_per_owner: int = 3,
                 keep_seconds: float = 900):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="index")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.max_active_per_owner = max_active_per_owner
        self.keep_seconds = keep_seconds

    def active(self, owner: str) -> list[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.owner == owner and j.state == "running"]

    def get(self, job_id: str, owner: str) -> Job | None:
        """The job, only for the account that started it."""
        with self._lock:
            job = self._jobs.get(job_id)
        return job if job and job.owner == owner else None

    def submit(self, owner: str, library: DocumentLibrary,
               uploads: list[tuple[str, bytes]], who: str = "") -> Job | None:
        """Queue the uploads. None if the owner already has too many jobs running."""
        self._prune()
        with self._lock:
            running = sum(1 for j in self._jobs.values()
                          if j.owner == owner and j.state == "running")
            if running >= self.max_active_per_owner:
                return None
            job = Job(secrets.token_urlsafe(12), owner, [FileProgress(n) for n, _ in uploads])
            self._jobs[job.id] = job
        self._pool.submit(self._run, job, library, uploads, who)
        return job

    def _run(self, job: Job, library: DocumentLibrary, uploads: list[tuple[str, bytes]],
             who: str) -> None:
        try:
            for fp, (name, data) in zip(job.files, uploads, strict=True):
                fp.state = "indexing"

                def on_file(doc: str, fp: FileProgress = fp) -> None:
                    fp.current, fp.done, fp.total = doc, 0, 0

                def on_embedded(done: int, total: int, fp: FileProgress = fp) -> None:
                    fp.done, fp.total = done, total

                for r in library.add(name, data, on_file=on_file, on_embedded=on_embedded):
                    job.results.append(r.to_dict())
                    log.info("upload by %s: %s %s %s", who, r.name, r.status, r.message)
                fp.state = "done"
        except Exception:  # library.add reports per-file errors; this is a bug guard
            log.exception("indexing job %s failed", job.id)
            job.results.append({"name": "upload", "status": "error",
                                "message": "indexing failed unexpectedly", "pages": 0,
                                "chunks": 0, "from_zip": ""})
        finally:
            for fp in job.files:
                fp.state = "done"
            job.finished_at = time.monotonic()
            job.state = "done"

    def _prune(self) -> None:
        cutoff = time.monotonic() - self.keep_seconds
        with self._lock:
            for job_id in [j.id for j in self._jobs.values()
                           if j.state == "done" and j.finished_at < cutoff]:
                del self._jobs[job_id]

    def wait(self, job: Job, timeout: float = 30) -> Job:
        """Block until the job finishes (tests and scripts)."""
        end = time.monotonic() + timeout
        while job.state != "done" and time.monotonic() < end:
            time.sleep(0.02)
        return job
