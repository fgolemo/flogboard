"""SQLite project store: stdlib sqlite3, one table, per-step state as JSON columns, schema created on startup.

Large data (photos, masks, the dense traced outline, exports) lives in files under data/projects/<id>/; the
database only holds small state.
"""

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    step        TEXT NOT NULL DEFAULT 'upload',   -- upload | trace | mount | download
    status      TEXT NOT NULL DEFAULT 'new',      -- new | analyzing | traced | generating | generated | error
    error       TEXT,
    photo       TEXT,   -- JSON: photo metadata
    paper       TEXT,   -- JSON: corners, confidence, orientation
    trace       TEXT,   -- JSON: offset_mm, tolerance_mm, polygon (editable outline)
    mount       TEXT,   -- JSON: mode, selection/shapes, params, pegboard, include_hooks
    model       TEXT,   -- JSON: generated files, hook count, timings
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
"""
JSON_FIELDS = ("photo", "paper", "trace", "mount", "model")
FIELDS = ("name", "step", "status", "error", *JSON_FIELDS)


class NotFoundError(KeyError):
    pass


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for f in JSON_FIELDS:
            d[f] = json.loads(d[f]) if d[f] else None
        return d

    def create(self, name: str) -> dict[str, Any]:
        now = time.time()
        pid = uuid.uuid4().hex[:12]
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO projects (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)", (pid, name, now, now)
            )
        return self.get(pid)

    def get(self, pid: str) -> dict[str, Any]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        if row is None:
            raise NotFoundError(pid)
        return self._row(row)

    def list(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [self._row(r) for r in rows]

    def update(self, pid: str, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - set(FIELDS)
        if unknown:
            raise ValueError(f"unknown fields: {unknown}")
        values = {k: json.dumps(v) if k in JSON_FIELDS and v is not None else v for k, v in fields.items()}
        values["updated_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in values)
        with self._lock, self._conn() as c:
            cur = c.execute(f"UPDATE projects SET {sets} WHERE id = ?", (*values.values(), pid))  # noqa: S608
            if cur.rowcount == 0:
                raise NotFoundError(pid)
        return self.get(pid)

    def delete(self, pid: str) -> None:
        with self._lock, self._conn() as c:
            if c.execute("DELETE FROM projects WHERE id = ?", (pid,)).rowcount == 0:
                raise NotFoundError(pid)

    def reset_interrupted(self) -> int:
        """Jobs cannot survive a restart: mark projects stuck in a running state as failed."""
        with self._lock, self._conn() as c:
            cur = c.execute(
                "UPDATE projects SET status = 'error', error = 'interrupted by a server restart, please retry', "
                "updated_at = ? WHERE status IN ('analyzing', 'generating')",
                (time.time(),),
            )
            return cur.rowcount
