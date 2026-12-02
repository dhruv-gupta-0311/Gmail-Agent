"""SQLite-backed repository for processed thread state and window metrics.

Design notes – repository pattern
----------------------------------
``ThreadRepository`` is a ``typing.Protocol`` (structural subtyping).  Any
class that implements the same method signatures satisfies it without
inheriting from it.  Stage 6 drops in a ``DynamoDBRepository`` that fulfils
the same contract; every call site in the pipeline holds a ``ThreadRepository``
reference and needs zero changes.

Schema decisions
----------------
* ``processed_threads`` – one row per thread, keyed on ``thread_id``.
  ``turn_state`` is stored as a plain string so the value is readable in any
  SQLite browser without a schema lookup.  ``processed_at`` is an ISO-8601
  UTC string for portability.

* ``window_metrics`` – one row per snapshot, keyed on ``window_start`` (ISO-8601
  UTC).  The full ``WindowMetrics`` payload is stored as JSON in
  ``metrics_json`` so the schema never needs an ``ALTER TABLE`` when new fields
  are added to the Pydantic model.

Parameterised queries are used throughout to prevent SQL-injection even
though the inputs here are internal; it is the correct habit regardless.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Protocol, runtime_checkable

from src.models import WindowMetrics


# ---------------------------------------------------------------------------
# Repository Protocol (the interface that DynamoDB etc. must satisfy)
# ---------------------------------------------------------------------------

@runtime_checkable
class ThreadRepository(Protocol):
    """Minimal persistence contract for the email-intelligence pipeline."""

    def save_thread_state(self, thread_id: str, turn_state: str) -> None:
        """Persist the turn state for a thread, upserting on thread_id."""
        ...

    def get_thread_state(self, thread_id: str) -> str | None:
        """Return the stored turn state for thread_id, or None if unknown."""
        ...

    def save_window_metrics(self, metrics: WindowMetrics) -> None:
        """Persist a WindowMetrics snapshot, upserting on window_start."""
        ...

    def get_window_metrics(self, window_start: datetime) -> WindowMetrics | None:
        """Return the stored WindowMetrics for the given window_start, or None."""
        ...

    def list_threads_by_state(self, turn_state: str) -> list[str]:
        """Return all thread_ids whose turn_state matches the given value."""
        ...


# ---------------------------------------------------------------------------
# SQLite implementation
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS processed_threads (
    thread_id    TEXT PRIMARY KEY,
    turn_state   TEXT NOT NULL,
    processed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS window_metrics (
    window_start TEXT PRIMARY KEY,
    metrics_json TEXT NOT NULL
);
"""


class SQLiteStore:
    """SQLite implementation of :class:`ThreadRepository`.

    Args:
        db_path: Filesystem path for the SQLite database file.  The parent
            directory is created automatically if it does not exist.
            Pass ``":memory:"`` for an in-process test database.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Context manager support (optional convenience)
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Thread state
    # ------------------------------------------------------------------

    def save_thread_state(self, thread_id: str, turn_state: str) -> None:
        """Upsert the turn state for a thread."""
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO processed_threads (thread_id, turn_state, processed_at)
            VALUES (?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                turn_state   = excluded.turn_state,
                processed_at = excluded.processed_at
            """,
            (thread_id, turn_state, now_iso),
        )
        self._conn.commit()

    def get_thread_state(self, thread_id: str) -> str | None:
        """Return the stored turn state, or None if the thread is unknown."""
        row = self._conn.execute(
            "SELECT turn_state FROM processed_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return row["turn_state"] if row else None

    def list_threads_by_state(self, turn_state: str) -> list[str]:
        """Return all thread_ids whose current turn_state matches."""
        rows = self._conn.execute(
            "SELECT thread_id FROM processed_threads WHERE turn_state = ? ORDER BY processed_at DESC",
            (turn_state,),
        ).fetchall()
        return [row["thread_id"] for row in rows]

    # ------------------------------------------------------------------
    # Window metrics
    # ------------------------------------------------------------------

    def save_window_metrics(self, metrics: WindowMetrics) -> None:
        """Upsert a WindowMetrics snapshot keyed on window_start."""
        key = metrics.window_start.isoformat()
        payload = metrics.model_dump_json()
        self._conn.execute(
            """
            INSERT INTO window_metrics (window_start, metrics_json)
            VALUES (?, ?)
            ON CONFLICT(window_start) DO UPDATE SET
                metrics_json = excluded.metrics_json
            """,
            (key, payload),
        )
        self._conn.commit()

    def get_window_metrics(self, window_start: datetime) -> WindowMetrics | None:
        """Return the stored WindowMetrics for a given window_start, or None."""
        key = window_start.isoformat()
        row = self._conn.execute(
            "SELECT metrics_json FROM window_metrics WHERE window_start = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return WindowMetrics.model_validate_json(row["metrics_json"])
