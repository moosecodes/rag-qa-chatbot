"""Durable server state in one SQLite file: rate-limit hits, the daily spend ledger (with
in-flight reservations) and upload jobs.

SQLite is enough for this deployment (one host, one container) and needs no extra service.
Every read-modify-write runs inside BEGIN IMMEDIATE, which takes SQLite's write lock up
front, so concurrent requests - threads here, or several worker processes sharing the
file - can't both pass a check and then both spend.

STATE_DB empty (the default outside Docker, and in tests) keeps the database in memory:
same code path, nothing on disk, reset on restart.

Schema changes: bump SCHEMA_VERSION and add a step to MIGRATIONS. Steps only ever add
tables or columns, so rolling back to an older release keeps working on a newer file (the
old code ignores what it doesn't know). Deleting the file is always safe: it holds no user
data, only counters and in-flight upload jobs.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

MIGRATIONS: dict[int, list[str]] = {
    1: [
        """CREATE TABLE IF NOT EXISTS rate_hits (
               bucket TEXT NOT NULL,      -- limiter name + client key
               ts     REAL NOT NULL)""",
        "CREATE INDEX IF NOT EXISTS rate_hits_bucket_ts ON rate_hits (bucket, ts)",
        "CREATE INDEX IF NOT EXISTS rate_hits_ts ON rate_hits (ts)",
        """CREATE TABLE IF NOT EXISTS spend (
               day   TEXT PRIMARY KEY,    -- UTC date, YYYY-MM-DD
               usd   REAL NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS reservations (
               id      TEXT PRIMARY KEY,
               day     TEXT NOT NULL,
               usd     REAL NOT NULL,
               created REAL NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS jobs (
               id       TEXT PRIMARY KEY,
               owner    TEXT NOT NULL,
               state    TEXT NOT NULL,    -- queued | running | done
               attempts INTEGER NOT NULL DEFAULT 0,
               created  REAL NOT NULL,
               finished REAL NOT NULL DEFAULT 0,
               body     TEXT NOT NULL)    -- JSON: files, results, who""",
    ],
}


class StateDB:
    def __init__(self, path: str | Path = ""):
        self.path = str(path) if path else ":memory:"
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by the app's threads (guarded by _lock); isolation_level=None
        # so transactions are explicit. timeout: how long to wait for another process's lock.
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None,
                                     timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        if self.persistent:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._migrate()

    @property
    def persistent(self) -> bool:
        return self.path != ":memory:"

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """An immediate (write-locked) transaction: atomic across threads and processes."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def _migrate(self) -> None:
        with self.tx() as db:
            current = db.execute("PRAGMA user_version").fetchone()[0]
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for stmt in MIGRATIONS[version]:
                    db.execute(stmt)
            if current < SCHEMA_VERSION:
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
