"""End-to-end daily email intelligence pipeline orchestrator.

Design note — per-thread failure isolation
-------------------------------------------
Every per-thread operation (parse, classify, analyze) is wrapped in its own
``try/except``.  A failure on thread N logs a warning and records ``None``
for that thread; threads N+1 … M are unaffected.  The SQLite writes for
turn-state and the Bedrock call are intentionally separate: a successful
classify step is persisted even if the subsequent Bedrock call fails.

This means:
* One malformed MIME payload never aborts the entire digest run.
* A transient Bedrock ``ThrottlingException`` on thread 7 of 20 produces a
  safe fallback result for thread 7 and continues with threads 8–20.
* The HTML report is always rendered with whatever data was successfully
  collected; partial results are explicitly labelled as fallbacks by the
  analyzer layer.

Usage::

    uv run python -m src.main
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import boto3

from src.config import Settings
from src.gmail.auth import get_gmail_service
from src.gmail.client import fetch_active_threads
from src.intelligence.analyzer import analyze_thread
from src.models import EmailThread, ThreadIntelligence
from src.processing.parser import parse_raw_thread
from src.processing.thread_rules import classify_thread_turn, compute_window_metrics
from src.reporting.html_digest import render_daily_digest
from src.storage.sqlite_store import SQLiteStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_daily_digest(settings: Settings | None = None) -> Path:
    """Execute the full email intelligence pipeline and return the report path.

    Steps
    -----
    1. Load settings, initialise SQLiteStore, authenticate Gmail, create
       Bedrock client.
    2. Fetch active raw threads from Gmail and parse each into an EmailThread.
    3. Compute deterministic WindowMetrics and persist the snapshot.
    4. For each thread: classify turn state, run Bedrock analysis (or
       deterministic fallback), persist turn state.
    5. Render the HTML digest to ``data/reports/`` and print the path.

    Args:
        settings: Pre-constructed Settings instance, or None to load from
            the environment / ``.env`` file.

    Returns:
        Path to the written HTML digest file.
    """
    # ------------------------------------------------------------------ #
    # 1. Initialise                                                        #
    # ------------------------------------------------------------------ #
    if settings is None:
        settings = Settings()

    logger.info("Starting daily digest for %s (lookback %dh)",
                settings.user_email, settings.lookback_hours)

    store = SQLiteStore(settings.db_path)

    gmail_service = get_gmail_service(settings)
    logger.info("Gmail authenticated")

    bedrock_client = boto3.client(
        "bedrock-runtime",
        region_name=settings.aws_region,
    )
    logger.info("Bedrock client ready (region=%s, model=%s)",
                settings.aws_region, settings.bedrock_model_id)

    # ------------------------------------------------------------------ #
    # 2. Fetch and parse                                                   #
    # ------------------------------------------------------------------ #
    raw_threads = fetch_active_threads(gmail_service, settings.lookback_hours)
    logger.info("Fetched %d raw threads from Gmail", len(raw_threads))

    threads: list[EmailThread] = []
    for raw in raw_threads:
        try:
            threads.append(parse_raw_thread(raw))
        except Exception:  # noqa: BLE001
            tid = raw.get("id", "<unknown>")
            logger.warning("Failed to parse thread %s — skipping", tid, exc_info=True)

    logger.info("Parsed %d / %d threads", len(threads), len(raw_threads))

    # ------------------------------------------------------------------ #
    # 3. Window metrics                                                    #
    # ------------------------------------------------------------------ #
    metrics = compute_window_metrics(threads, settings.user_email, settings.lookback_hours)
    store.save_window_metrics(metrics)
    logger.info(
        "Metrics: received=%d  sent=%d  active_threads=%d",
        metrics.received_count,
        metrics.sent_count,
        metrics.thread_count,
    )

    # ------------------------------------------------------------------ #
    # 4. Per-thread classification and analysis                            #
    # ------------------------------------------------------------------ #
    # Each element is (thread, turn_state, intelligence) or None on failure.
    results: list[tuple[EmailThread, str, ThreadIntelligence] | None] = []

    for thread in threads:
        try:
            turn_state = classify_thread_turn(thread, settings.user_email)
        except Exception:  # noqa: BLE001
            logger.warning(
                "classify_thread_turn failed for %s — skipping", thread.thread_id,
                exc_info=True,
            )
            results.append(None)
            continue

        # Persist turn state before the Bedrock call so it is recorded
        # even if analysis fails later.
        try:
            store.save_thread_state(thread.thread_id, turn_state)
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to persist state for %s", thread.thread_id, exc_info=True
            )

        try:
            intel = analyze_thread(
                bedrock_client, thread, turn_state, settings.bedrock_model_id
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "analyze_thread failed for %s — using minimal fallback",
                thread.thread_id,
                exc_info=True,
            )
            intel = ThreadIntelligence(
                thread_id=thread.thread_id,
                subject=thread.subject,
                category="Work",
                priority="Medium",
                summary="Analysis unavailable; manual review required.",
                action_required=True,
                action_owner="User",
                deadline=None,
                evidence_quote=None,
            )

        results.append((thread, turn_state, intel))

    # Filter out None entries from skipped threads
    good_results: list[tuple[EmailThread, str, ThreadIntelligence]] = [
        r for r in results if r is not None
    ]

    logger.info(
        "Analysed %d / %d threads (%d skipped)",
        len(good_results),
        len(threads),
        len(threads) - len(good_results),
    )

    # ------------------------------------------------------------------ #
    # 5. Render report                                                     #
    # ------------------------------------------------------------------ #
    output_dir = Path("data/reports")
    report_path = render_daily_digest(metrics, good_results, output_dir)

    # CLI summary
    needs_reply = sum(
        1 for _, ts, _ in good_results
        if ts == "NEEDS_USER_REPLY"
    )
    awaiting = sum(
        1 for _, ts, _ in good_results
        if ts == "AWAITING_THEIR_REPLY"
    )
    noise = sum(
        1 for _, ts, _ in good_results
        if ts == "AUTOMATED_NOISE"
    )

    print(f"\n{'─' * 60}")
    print(f"  Daily Email Digest — {report_path.name}")
    print(f"{'─' * 60}")
    print(f"  Received       {metrics.received_count}")
    print(f"  Sent           {metrics.sent_count}")
    print(f"  Active threads {metrics.thread_count}")
    print(f"  Needs reply    {needs_reply}")
    print(f"  Awaiting them  {awaiting}")
    print(f"  Noise/low      {noise}")
    print(f"{'─' * 60}")
    print(f"  Report → {report_path.resolve()}")
    print(f"{'─' * 60}\n")

    return report_path


def main() -> None:
    try:
        run_daily_digest()
    except Exception:
        logger.exception("Pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
