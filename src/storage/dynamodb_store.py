"""DynamoDB-backed repository for processed thread state and window metrics.

Design notes – single-table design
------------------------------------
One DynamoDB table serves both entity types using a composite primary key:

  PK                           SK        Purpose
  ─────────────────────────── ────────  ─────────────────────────────────
  THREAD#<thread_id>           STATE     Turn-state record for a thread
  METRICS#<YYYY-MM-DD>         METRICS   WindowMetrics snapshot for a day

``GSI1`` (index name ``GSI1``) projects ``GSI1PK = turn_state`` so that
``list_threads_by_state`` can query the index rather than doing a full table
scan.  The projection is ``ALL`` so no additional fetch is needed.

``ttl`` attribute
-----------------
Every item carries a ``ttl`` attribute whose value is a Unix epoch timestamp
30 days in the future.  DynamoDB's TTL feature deletes expired items
automatically at no extra cost, keeping the table lean without a maintenance
job.

Protocol compliance
-------------------
``DynamoDBRepository`` satisfies the :class:`~src.storage.sqlite_store.ThreadRepository`
Protocol structurally (duck typing).  No inheritance is involved; the
``isinstance(repo, ThreadRepository)`` check passes because the protocol is
``@runtime_checkable`` and all five method signatures match exactly.  Upstream
business logic (``src/main.py``, ``src/lambda_handler.py``) holds a
``ThreadRepository`` reference and needs zero changes when switching backends.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from src.models import WindowMetrics
from src.storage.sqlite_store import ThreadRepository  # Protocol import

logger = logging.getLogger(__name__)

_TTL_DAYS = 30


def _ttl_epoch() -> int:
    """Return a Unix epoch 30 days from now for use as a DynamoDB TTL value."""
    return int((datetime.now(tz=timezone.utc) + timedelta(days=_TTL_DAYS)).timestamp())


def _thread_pk(thread_id: str) -> str:
    return f"THREAD#{thread_id}"


def _metrics_pk(window_start: datetime) -> str:
    return f"METRICS#{window_start.strftime('%Y-%m-%d')}"


class DynamoDBRepository:
    """DynamoDB implementation of :class:`~src.storage.sqlite_store.ThreadRepository`.

    Args:
        table: A ``boto3`` DynamoDB ``Table`` resource
            (``boto3.resource("dynamodb").Table("<table_name>")``).
        gsi_name: Name of the GSI used by ``list_threads_by_state``.
            Defaults to ``"GSI1"``.
    """

    def __init__(self, table, gsi_name: str = "GSI1") -> None:
        self._table = table
        self._gsi_name = gsi_name

    # ------------------------------------------------------------------
    # Thread state
    # ------------------------------------------------------------------

    def save_thread_state(self, thread_id: str, turn_state: str) -> None:
        """Upsert the turn state for a thread.

        DynamoDB ``put_item`` with the full item is the correct upsert
        primitive — there is no ``INSERT … ON CONFLICT`` equivalent.  The
        ``GSI1PK`` attribute carries ``turn_state`` so the GSI stays current.
        """
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        self._table.put_item(
            Item={
                "PK": _thread_pk(thread_id),
                "SK": "STATE",
                "thread_id": thread_id,
                "turn_state": turn_state,
                "GSI1PK": turn_state,
                "processed_at": now_iso,
                "ttl": _ttl_epoch(),
            }
        )

    def get_thread_state(self, thread_id: str) -> str | None:
        """Return the stored turn state, or None if the thread is unknown."""
        resp = self._table.get_item(
            Key={"PK": _thread_pk(thread_id), "SK": "STATE"},
            ProjectionExpression="turn_state",
        )
        item = resp.get("Item")
        return item["turn_state"] if item else None

    def list_threads_by_state(self, turn_state: str) -> list[str]:
        """Return all thread_ids whose current turn_state matches.

        Queries ``GSI1`` where ``GSI1PK = turn_state``.  Follows
        ``LastEvaluatedKey`` for pagination so large result sets are
        fully returned.
        """
        from boto3.dynamodb.conditions import Key as DynKey

        thread_ids: list[str] = []
        kwargs: dict = {
            "IndexName": self._gsi_name,
            "KeyConditionExpression": DynKey("GSI1PK").eq(turn_state),
            "ProjectionExpression": "thread_id",
        }

        while True:
            resp = self._table.query(**kwargs)
            for item in resp.get("Items", []):
                thread_ids.append(item["thread_id"])
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            kwargs["ExclusiveStartKey"] = last_key

        return thread_ids

    # ------------------------------------------------------------------
    # Window metrics
    # ------------------------------------------------------------------

    def save_window_metrics(self, metrics: WindowMetrics) -> None:
        """Upsert a WindowMetrics snapshot keyed on window_start date."""
        self._table.put_item(
            Item={
                "PK": _metrics_pk(metrics.window_start),
                "SK": "METRICS",
                "metrics_json": metrics.model_dump_json(),
                "ttl": _ttl_epoch(),
            }
        )

    def get_window_metrics(self, window_start: datetime) -> WindowMetrics | None:
        """Return the stored WindowMetrics for a given window_start, or None."""
        resp = self._table.get_item(
            Key={"PK": _metrics_pk(window_start), "SK": "METRICS"},
            ProjectionExpression="metrics_json",
        )
        item = resp.get("Item")
        if item is None:
            return None
        return WindowMetrics.model_validate_json(item["metrics_json"])
