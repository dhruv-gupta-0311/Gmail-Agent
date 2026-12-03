"""AWS Lambda entrypoint for the serverless Daily Email Intelligence Agent.

Design note — cloud vs local mode
----------------------------------
The Lambda handler uses the same business logic as ``src/main.py`` but swaps
in cloud-native adapters:

* **Storage**: ``DynamoDBRepository`` instead of ``SQLiteStore``.
* **Gmail auth**: ``get_gmail_service_from_secrets`` (AWS Secrets Manager)
  instead of ``get_gmail_service`` (local OAuth files).
* **Delivery**: ``send_digest_email`` (Amazon SES) instead of writing the
  report to a local file path.

All three choices are controlled by ``Settings`` fields.  The pipeline logic
(fetch, parse, classify, analyze, render) is identical in both modes.

Invocation
----------
The Lambda function is triggered by an EventBridge rule on a cron schedule
(``template.yaml`` defines ``cron(30 2 * * ? *)`` = 08:00 AM IST daily).

The ``event`` parameter is ignored; the function takes no input.

Environment variables
---------------------
The handler reads all configuration from environment variables (injected by
the SAM template):

* ``STORAGE_BACKEND`` → "dynamodb"
* ``DYNAMODB_TABLE_NAME`` → logical name of the DynamoDB table
* ``GOOGLE_OAUTH_SECRET_NAME`` → Secrets Manager secret name
* ``USER_EMAIL`` → Gmail account to process
* ``LOOKBACK_HOURS`` → how far back to scan (default 24)
* ``AWS_REGION`` → already injected by Lambda runtime
* ``BEDROCK_MODEL_ID`` → inference profile ARN
* ``SES_SENDER_EMAIL`` → verified sender identity
* ``SES_RECIPIENT_EMAIL`` → where to send the digest

Returns
-------
An HTTP 200-style dict:

.. code-block:: python

    {
        "statusCode": 200,
        "body": json.dumps({
            "message": "Digest sent",
            "metrics": { ... },
            "ses_message_id": "...",
        }),
    }

On error, returns a 500-style dict with the exception message.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import boto3

from src.config import Settings
from src.gmail.client import fetch_active_threads
from src.gmail.secrets_auth import get_gmail_service_from_secrets
from src.intelligence.analyzer import analyze_thread
from src.models import EmailThread, ThreadIntelligence
from src.processing.parser import parse_raw_thread
from src.processing.thread_rules import classify_thread_turn, compute_window_metrics
from src.reporting.html_digest import render_daily_digest
from src.reporting.ses_sender import send_digest_email
from src.storage.dynamodb_store import DynamoDBRepository

# Lambda logging setup (logs go to CloudWatch)
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


def lambda_handler(event, context):
    """AWS Lambda entrypoint for the Daily Email Intelligence Agent.

    Args:
        event: EventBridge event payload (ignored).
        context: Lambda ``Context`` object.

    Returns:
        A dict with ``statusCode`` and ``body`` keys.
    """
    try:
        settings = Settings()

        # Validate required cloud settings
        if settings.storage_backend == "dynamodb" and not settings.dynamodb_table_name:
            raise ValueError("DYNAMODB_TABLE_NAME required when STORAGE_BACKEND=dynamodb")
        if not settings.google_oauth_secret_name:
            raise ValueError("GOOGLE_OAUTH_SECRET_NAME required in Lambda")
        if not settings.ses_sender_email or not settings.ses_recipient_email:
            raise ValueError("SES_SENDER_EMAIL and SES_RECIPIENT_EMAIL required in Lambda")

        logger.info(
            "Starting Lambda handler for %s (lookback %dh)",
            settings.user_email,
            settings.lookback_hours,
        )

        # ------------------------------------------------------------------ #
        # 1. Initialise                                                        #
        # ------------------------------------------------------------------ #
        # Storage
        if settings.storage_backend == "dynamodb":
            dynamodb = boto3.resource("dynamodb", region_name=settings.aws_region)
            table = dynamodb.Table(settings.dynamodb_table_name)
            store = DynamoDBRepository(table)
            logger.info("Using DynamoDB table %s", settings.dynamodb_table_name)
        else:
            # Fallback to SQLite (should not happen in production Lambda)
            from src.storage.sqlite_store import SQLiteStore
            store = SQLiteStore(settings.db_path)
            logger.info("Using SQLite (local fallback)")

        # Gmail
        gmail_service = get_gmail_service_from_secrets(
            settings.google_oauth_secret_name,
            settings.aws_region,
        )
        logger.info("Gmail authenticated from Secrets Manager")

        # Bedrock
        bedrock_client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        logger.info("Bedrock client ready")

        # ------------------------------------------------------------------ #
        # 2. Fetch and parse                                                   #
        # ------------------------------------------------------------------ #
        raw_threads = fetch_active_threads(gmail_service, settings.lookback_hours)
        logger.info("Fetched %d raw threads", len(raw_threads))

        threads: list[EmailThread] = []
        for raw in raw_threads:
            try:
                threads.append(parse_raw_thread(raw))
            except Exception:  # noqa: BLE001
                tid = raw.get("id", "<unknown>")
                logger.warning("Failed to parse thread %s", tid, exc_info=True)

        logger.info("Parsed %d threads", len(threads))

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
        results: list[tuple[EmailThread, str, ThreadIntelligence] | None] = []

        for thread in threads:
            try:
                turn_state = classify_thread_turn(thread, settings.user_email)
            except Exception:  # noqa: BLE001
                logger.warning("classify_thread_turn failed for %s", thread.thread_id, exc_info=True)
                results.append(None)
                continue

            try:
                store.save_thread_state(thread.thread_id, turn_state)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to persist state for %s", thread.thread_id, exc_info=True)

            try:
                intel = analyze_thread(
                    bedrock_client, thread, turn_state, settings.bedrock_model_id
                )
            except Exception:  # noqa: BLE001
                logger.warning("analyze_thread failed for %s", thread.thread_id, exc_info=True)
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

        good_results: list[tuple[EmailThread, str, ThreadIntelligence]] = [
            r for r in results if r is not None
        ]
        logger.info("Analysed %d threads", len(good_results))

        # ------------------------------------------------------------------ #
        # 5. Render report                                                     #
        # ------------------------------------------------------------------ #
        # Lambda ephemeral /tmp storage
        output_dir = Path("/tmp/reports")
        report_path = render_daily_digest(metrics, good_results, output_dir)
        html_body = report_path.read_text(encoding="utf-8")

        # Plain-text fallback (simple summary)
        text_fallback = (
            f"Daily Email Intelligence Digest\n\n"
            f"Received: {metrics.received_count}\n"
            f"Sent: {metrics.sent_count}\n"
            f"Active threads: {metrics.thread_count}\n\n"
            f"View the full report in an HTML-enabled email client."
        )

        # ------------------------------------------------------------------ #
        # 6. Send via SES                                                      #
        # ------------------------------------------------------------------ #
        ses_client = boto3.client("sesv2", region_name=settings.aws_region)
        message_id = send_digest_email(
            ses_client,
            sender=settings.ses_sender_email,
            recipient=settings.ses_recipient_email,
            subject=f"Daily Email Digest — {report_path.stem}",
            html_body=html_body,
            text_fallback=text_fallback,
        )
        logger.info("Digest sent to %s", settings.ses_recipient_email)

        # ------------------------------------------------------------------ #
        # 7. Response                                                          #
        # ------------------------------------------------------------------ #
        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Digest sent successfully",
                "metrics": {
                    "received": metrics.received_count,
                    "sent": metrics.sent_count,
                    "threads": metrics.thread_count,
                },
                "ses_message_id": message_id,
            }),
        }

    except Exception as exc:  # noqa: BLE001
        logger.exception("Lambda handler failed")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(exc)}),
        }
