"""Deterministic metrics and turn-state classification for email threads.

Design notes
------------
Turn-state is a decision every knowledge-worker makes dozens of times a day:
"Is the ball in my court?"  Two signals answer this without an LLM:

1. **Last sender identity** – sort the thread's messages by timestamp and
   inspect the ``From`` header of the final one.  If it matches
   ``user_email``, the user sent the last message → ``AWAITING_THEIR_REPLY``.
   If it came from someone else, the user is expected to respond →
   ``NEEDS_USER_REPLY``.

2. **Automation markers** – newsletters, CI/CD notifications, and mailing
   list digests consistently carry machine-readable headers.  Three are
   checked in priority order:

   * ``List-Unsubscribe`` – present on virtually every newsletter / mailing
     list message (RFC 2369).
   * ``Precedence: bulk | list | junk`` – set by bulk-sending infrastructure.
   * ``Auto-Submitted`` – set by autoresponders and notification systems
     (RFC 3834).
   * Sender address contains ``noreply``, ``no-reply``, or ``donotreply``.

   Any match → ``AUTOMATED_NOISE``.  Automation check runs first so a
   newsletter that happens to be addressed to the user is never surfaced as
   something requiring a reply.

Keeping this logic deterministic means:
* Tests are fast and cheap – no API stubs, no prompt engineering.
* Results are reproducible – two runs of the pipeline on the same data
  produce identical classifications.
* The LLM stage that follows can trust the classification as a hard filter
  rather than re-derive it.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from src.models import EmailMessage, EmailThread, WindowMetrics

# ---------------------------------------------------------------------------
# Turn-state labels
# ---------------------------------------------------------------------------

NEEDS_USER_REPLY = "NEEDS_USER_REPLY"
AWAITING_THEIR_REPLY = "AWAITING_THEIR_REPLY"
AUTOMATED_NOISE = "AUTOMATED_NOISE"

# Matches common noreply sender patterns in the From address
_NOREPLY_RE = re.compile(r"no[_\-]?reply|donotreply", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_automated(message: EmailMessage) -> bool:
    """Return True if any well-known automation header is present."""
    h = {k.lower(): v.lower() for k, v in message.headers.items()}

    if "list-unsubscribe" in h:
        return True

    precedence = h.get("precedence", "")
    if any(p in precedence for p in ("bulk", "list", "junk")):
        return True

    if "auto-submitted" in h and h["auto-submitted"] != "no":
        return True

    if _NOREPLY_RE.search(message.sender):
        return True

    return False


def _normalise_email(address: str) -> str:
    """Extract and lowercase the bare email address from a display-name string.

    Handles both ``"Alice <alice@example.com>"`` and bare ``alice@example.com``
    formats.
    """
    match = re.search(r"<([^>]+)>", address)
    if match:
        return match.group(1).strip().lower()
    return address.strip().lower()


# ---------------------------------------------------------------------------
# Public API – turn-state classification
# ---------------------------------------------------------------------------

def classify_thread_turn(thread: EmailThread, user_email: str) -> str:
    """Classify a thread's current turn state.

    Args:
        thread: A fully parsed ``EmailThread``.
        user_email: The account owner's email address (lowercase comparison).

    Returns:
        One of :data:`NEEDS_USER_REPLY`, :data:`AWAITING_THEIR_REPLY`, or
        :data:`AUTOMATED_NOISE`.
    """
    if not thread.messages:
        return AUTOMATED_NOISE

    # Automation check on any message in the thread (a newsletter reply stays
    # noise even if the user has somehow responded)
    for msg in thread.messages:
        if _is_automated(msg):
            return AUTOMATED_NOISE

    # Sort chronologically and inspect the last message
    sorted_msgs = sorted(thread.messages, key=lambda m: m.timestamp)
    last_msg = sorted_msgs[-1]

    last_sender = _normalise_email(last_msg.sender)
    owner = _normalise_email(user_email)

    if last_sender == owner:
        return AWAITING_THEIR_REPLY

    return NEEDS_USER_REPLY


# ---------------------------------------------------------------------------
# Public API – window metrics
# ---------------------------------------------------------------------------

def compute_window_metrics(
    threads: list[EmailThread],
    user_email: str,
    lookback_hours: int,
) -> WindowMetrics:
    """Compute deterministic sent/received/thread counts for a time window.

    The window is defined as ``[now - lookback_hours, now)``.  Only messages
    whose timestamps fall inside this window contribute to the counts.

    Args:
        threads: All active threads retrieved for the window.
        user_email: The account owner's email address used to distinguish
            sent from received messages.
        lookback_hours: Width of the analysis window in hours.

    Returns:
        A :class:`~src.models.WindowMetrics` instance with exact counts.
    """
    now = datetime.now(tz=timezone.utc)
    window_seconds = lookback_hours * 3600
    window_start = datetime.fromtimestamp(
        now.timestamp() - window_seconds, tz=timezone.utc
    )

    owner = _normalise_email(user_email)

    sent_count = 0
    received_count = 0
    active_thread_ids: set[str] = set()

    for thread in threads:
        thread_has_window_message = False
        for msg in thread.messages:
            if msg.timestamp < window_start or msg.timestamp > now:
                continue
            thread_has_window_message = True
            sender = _normalise_email(msg.sender)
            if sender == owner:
                sent_count += 1
            else:
                received_count += 1
        if thread_has_window_message:
            active_thread_ids.add(thread.thread_id)

    return WindowMetrics(
        window_start=window_start,
        window_end=now,
        sent_count=sent_count,
        received_count=received_count,
        thread_count=len(active_thread_ids),
    )
