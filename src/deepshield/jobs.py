"""Job store (SQLite) and a single background worker.

The API answers at once with a job id and the analysis runs in the worker, so
a slow video never blocks the gateway. In the prototype the worker is a thread
in the same process; the job table is the same contract a Redis/RQ worker
would use, so moving the worker out of process does not change the API.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    status TEXT NOT NULL,           -- queued | running | done | failed
    created REAL NOT NULL,
    finished REAL,
    media_sha256 TEXT NOT NULL,
    suffix TEXT NOT NULL,
    decision TEXT,
    result TEXT,                    -- JSON, operator view
    error TEXT
)
"""


class JobStore:
    def __init__(self, path: Path) -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(SCHEMA)
            self._conn.commit()

    def create(self, subject: str, media_sha256: str, suffix: str) -> str:
        job_id = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO jobs (id, subject, status, created, media_sha256, suffix) VALUES (?,?,?,?,?,?)",
                (job_id, subject, "queued", time.time(), media_sha256, suffix))
            self._conn.commit()
        return job_id

    def update(self, job_id: str, **fields) -> None:
        if "result" in fields and fields["result"] is not None:
            fields["result"] = json.dumps(fields["result"])
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))
            self._conn.commit()

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d


class Worker:
    def __init__(self, fn: Callable[[str], None], threads: int = 1) -> None:
        self._fn = fn
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="deepshield-worker")

    def submit(self, job_id: str):
        return self._pool.submit(self._fn, job_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)
