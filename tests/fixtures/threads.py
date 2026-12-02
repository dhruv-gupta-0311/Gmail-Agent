"""Synthetic Gmail API thread fixtures for unit tests.

Each fixture is a plain dict that mirrors the structure returned by
``users.threads.get(format="full")``.  The ``body.data`` values are
real base64url-encoded strings so the parser can be exercised end-to-end.

Fixture catalogue
-----------------
unanswered_sent_thread
    A two-message thread where the user sent the last message and has
    received no reply.  Turn state → AWAITING_THEIR_REPLY.

resolved_thread
    A three-message thread where the latest message is an inbound reply.
    Turn state → NEEDS_USER_REPLY.

newsletter_thread
    A single newsletter message carrying ``List-Unsubscribe``.
    Turn state → AUTOMATED_NOISE.

html_only_thread
    A single message with no ``text/plain`` part; body is HTML only.
    Verifies the BS4 fallback path in the parser.

multi_turn_thread
    A five-message back-and-forth between user and contact, with a quoted
    reply chain in the last body.  Verifies quote stripping and correct
    sent/received counts.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _b64(text: str) -> str:
    """Return base64url-encoded text with no padding (as Gmail omits it)."""
    return base64.urlsafe_b64encode(text.encode()).rstrip(b"=").decode()


def _iso(offset_minutes: int = 0) -> str:
    """Return an RFC 2822-style date string relative to a base 2 hours ago.

    Using a recent base means fixture messages always fall inside a standard
    lookback window (e.g. 24 hours) regardless of when the tests run.
    """
    # Anchor 2 hours before "now" so offset_minutes=0…90 stay well inside any
    # 24-hour lookback window.
    base = datetime.now(tz=timezone.utc) - timedelta(hours=2)
    dt = base + timedelta(minutes=offset_minutes)
    return dt.strftime("%a, %d %b %Y %H:%M:%S +0000")


def _make_message(
    msg_id: str,
    thread_id: str,
    from_addr: str,
    to_addr: str,
    subject: str,
    date_offset_minutes: int,
    body_text: str | None = None,
    body_html: str | None = None,
    extra_headers: list[dict] | None = None,
) -> dict:
    """Build a minimal Gmail API message dict."""
    headers = [
        {"name": "Message-ID", "value": f"<{msg_id}@example.com>"},
        {"name": "From", "value": from_addr},
        {"name": "To", "value": to_addr},
        {"name": "Subject", "value": subject},
        {"name": "Date", "value": _iso(date_offset_minutes)},
    ]
    if extra_headers:
        headers.extend(extra_headers)

    if body_text is not None:
        payload: dict = {
            "mimeType": "text/plain",
            "headers": headers,
            "body": {"data": _b64(body_text)},
        }
    elif body_html is not None:
        payload = {
            "mimeType": "text/html",
            "headers": headers,
            "body": {"data": _b64(body_html)},
        }
    else:
        payload = {
            "mimeType": "text/plain",
            "headers": headers,
            "body": {"data": _b64("")},
        }

    return {"id": msg_id, "threadId": thread_id, "payload": payload}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

USER_EMAIL = "user@example.com"
CONTACT_EMAIL = "contact@example.com"


def unanswered_sent_thread() -> dict:
    """User sent the last message; no reply received yet."""
    tid = "thread_sent_001"
    return {
        "id": tid,
        "messages": [
            _make_message(
                msg_id="msg_001",
                thread_id=tid,
                from_addr=CONTACT_EMAIL,
                to_addr=USER_EMAIL,
                subject="Project update",
                date_offset_minutes=0,
                body_text="Hey, can we sync tomorrow?",
            ),
            _make_message(
                msg_id="msg_002",
                thread_id=tid,
                from_addr=USER_EMAIL,
                to_addr=CONTACT_EMAIL,
                subject="Re: Project update",
                date_offset_minutes=30,
                body_text="Sure, 10am works for me.",
            ),
        ],
    }


def resolved_thread() -> dict:
    """Contact replied last; user has an unread inbound message."""
    tid = "thread_resolved_001"
    return {
        "id": tid,
        "messages": [
            _make_message(
                msg_id="msg_010",
                thread_id=tid,
                from_addr=USER_EMAIL,
                to_addr=CONTACT_EMAIL,
                subject="Invoice #42",
                date_offset_minutes=0,
                body_text="Please find the invoice attached.",
            ),
            _make_message(
                msg_id="msg_011",
                thread_id=tid,
                from_addr=CONTACT_EMAIL,
                to_addr=USER_EMAIL,
                subject="Re: Invoice #42",
                date_offset_minutes=60,
                body_text="Got it, paying now.",
            ),
            _make_message(
                msg_id="msg_012",
                thread_id=tid,
                from_addr=CONTACT_EMAIL,
                to_addr=USER_EMAIL,
                subject="Re: Invoice #42",
                date_offset_minutes=90,
                body_text="Payment sent!",
            ),
        ],
    }


def newsletter_thread() -> dict:
    """Newsletter email with List-Unsubscribe header → AUTOMATED_NOISE."""
    tid = "thread_newsletter_001"
    return {
        "id": tid,
        "messages": [
            _make_message(
                msg_id="msg_020",
                thread_id=tid,
                from_addr="news@digest.example.com",
                to_addr=USER_EMAIL,
                subject="Weekly digest",
                date_offset_minutes=0,
                body_text="This week's top stories...",
                extra_headers=[
                    {"name": "List-Unsubscribe", "value": "<mailto:unsub@digest.example.com>"},
                    {"name": "Precedence", "value": "bulk"},
                ],
            ),
        ],
    }


def html_only_thread() -> dict:
    """Single message with HTML body only; no text/plain part."""
    tid = "thread_html_001"
    html_body = (
        "<html><body>"
        "<p>Hello <b>World</b>!</p>"
        "<p>This is an HTML-only email.</p>"
        "</body></html>"
    )
    return {
        "id": tid,
        "messages": [
            _make_message(
                msg_id="msg_030",
                thread_id=tid,
                from_addr=CONTACT_EMAIL,
                to_addr=USER_EMAIL,
                subject="HTML only",
                date_offset_minutes=0,
                body_html=html_body,
            ),
        ],
    }


def multi_turn_thread() -> dict:
    """Five-message back-and-forth; last body includes a quoted reply chain."""
    tid = "thread_multiturn_001"
    # The last message body has a quoted chain that the parser must strip
    last_body = (
        "Sounds good, let's go with Friday.\n\n"
        "On Sat, 01 Jun 2024 at 09:30, contact@example.com wrote:\n"
        "> What day works for you?\n"
        "> I'm free Thursday or Friday.\n"
    )
    return {
        "id": tid,
        "messages": [
            _make_message(
                msg_id="msg_040",
                thread_id=tid,
                from_addr=USER_EMAIL,
                to_addr=CONTACT_EMAIL,
                subject="Catch-up",
                date_offset_minutes=0,
                body_text="Want to catch up this week?",
            ),
            _make_message(
                msg_id="msg_041",
                thread_id=tid,
                from_addr=CONTACT_EMAIL,
                to_addr=USER_EMAIL,
                subject="Re: Catch-up",
                date_offset_minutes=20,
                body_text="Sure!",
            ),
            _make_message(
                msg_id="msg_042",
                thread_id=tid,
                from_addr=USER_EMAIL,
                to_addr=CONTACT_EMAIL,
                subject="Re: Catch-up",
                date_offset_minutes=40,
                body_text="Great, when are you free?",
            ),
            _make_message(
                msg_id="msg_043",
                thread_id=tid,
                from_addr=CONTACT_EMAIL,
                to_addr=USER_EMAIL,
                subject="Re: Catch-up",
                date_offset_minutes=60,
                body_text="What day works for you?\nI'm free Thursday or Friday.",
            ),
            _make_message(
                msg_id="msg_044",
                thread_id=tid,
                from_addr=USER_EMAIL,
                to_addr=CONTACT_EMAIL,
                subject="Re: Catch-up",
                date_offset_minutes=80,
                body_text=last_body,
            ),
        ],
    }


def noreply_thread() -> dict:
    """Notification from a noreply sender → AUTOMATED_NOISE."""
    tid = "thread_noreply_001"
    return {
        "id": tid,
        "messages": [
            _make_message(
                msg_id="msg_050",
                thread_id=tid,
                from_addr="no-reply@github.com",
                to_addr=USER_EMAIL,
                subject="Your CI build passed",
                date_offset_minutes=0,
                body_text="Build #42 passed.",
            ),
        ],
    }
