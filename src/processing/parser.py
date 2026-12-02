"""MIME body parser: decodes Gmail API payloads into clean prose.

Design notes
------------
Gmail's ``users.threads.get(format="full")`` returns each message as a
``payload`` dict.  The structure has two shapes:

* **Simple message** – ``payload.body.data`` contains the entire body,
  base64url-encoded.  ``payload.mimeType`` is ``text/plain`` or
  ``text/html``.

* **Multipart message** – ``payload.parts`` is a list of parts, each of
  which may itself have a ``parts`` list (e.g. ``multipart/mixed`` →
  ``multipart/alternative`` → ``text/plain`` / ``text/html``).  Attachments
  appear as parts whose ``filename`` is non-empty; we skip those.

Base64url uses ``-`` and ``_`` instead of ``+`` and ``/``, and Gmail
sometimes omits the ``=`` padding.  ``base64.urlsafe_b64decode`` handles the
alphabet but not missing padding, so we re-pad before decoding.

Quote stripping is applied *before* the text is stored so that:

1. Each LLM call sees each fact exactly once (no stale copies of a deadline
   sentence appearing in every reply).
2. Token budgets stay predictable – a 10-message thread should not carry
   10× the same context.
"""

from __future__ import annotations

import base64
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from bs4 import BeautifulSoup

from src.models import EmailMessage, EmailThread

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Matches the standard Outlook / Gmail quote attribution line, e.g.:
#   "On Mon, 1 Jan 2024 at 10:00, Alice <alice@example.com> wrote:"
# The pattern is intentionally loose – real clients vary the exact phrasing.
_REPLY_ATTRIBUTION_RE = re.compile(
    r"\nOn .{10,200}wrote:\s*$",
    re.DOTALL | re.MULTILINE,
)

# Lines that begin with one or more ">" characters (quoted reply text)
_QUOTE_LINE_RE = re.compile(r"^>.*$", re.MULTILINE)

# Collapse runs of blank lines to a single blank line
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode_base64url(data: str) -> str:
    """Decode a base64url-encoded string to UTF-8 text.

    Adds ``=`` padding if necessary before decoding, then decodes bytes as
    UTF-8 with ``errors='replace'`` so malformed bytes never raise.
    """
    # Restore missing padding
    padding_needed = (4 - len(data) % 4) % 4
    data += "=" * padding_needed
    raw_bytes = base64.urlsafe_b64decode(data)
    return raw_bytes.decode("utf-8", errors="replace")


def _html_to_text(html: str) -> str:
    """Strip HTML tags and return normalised plain text."""
    soup = BeautifulSoup(html, "html.parser")
    # Replace <br>/<p> with newlines before stripping tags
    for tag in soup.find_all(["br", "p", "div", "li"]):
        tag.insert_before("\n")
    return soup.get_text(separator="")


def _strip_reply_chains(text: str) -> str:
    """Remove quoted reply chains from plain text.

    Removes:
    * Attribution lines (``On ... wrote:``) and everything after them.
    * Lines that begin with one or more ``>`` characters.
    """
    # Remove everything from the first attribution line onwards
    text = _REPLY_ATTRIBUTION_RE.split(text)[0]
    # Remove individual quoted lines
    text = _QUOTE_LINE_RE.sub("", text)
    return text


def _normalize_whitespace(text: str) -> str:
    """Collapse multiple blank lines and strip leading/trailing whitespace."""
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_message_body(payload: dict) -> str:
    """Extract and clean the body text from a Gmail API message payload.

    Preference order:
    1. ``text/plain`` parts (decoded from base64url).
    2. ``text/html`` parts stripped via BeautifulSoup.
    3. Empty string when neither is found (e.g. attachment-only message).

    The returned string has quoted reply chains removed and whitespace
    normalised.

    Args:
        payload: The ``payload`` dict from a Gmail API message object.

    Returns:
        Clean, plain-text body suitable for downstream LLM consumption.
    """
    plain_parts: list[str] = []
    html_parts: list[str] = []

    _collect_parts(payload, plain_parts, html_parts)

    if plain_parts:
        raw = "\n".join(plain_parts)
    elif html_parts:
        raw = _html_to_text("\n".join(html_parts))
    else:
        return ""

    text = _strip_reply_chains(raw)
    return _normalize_whitespace(text)


def _collect_parts(
    part: dict,
    plain_parts: list[str],
    html_parts: list[str],
) -> None:
    """Recursively walk a MIME part tree, collecting text content.

    Skips parts that have a non-empty ``filename`` (attachments).
    """
    mime_type: str = part.get("mimeType", "")
    sub_parts: list[dict] = part.get("parts", [])
    body: dict = part.get("body", {})
    filename: str = part.get("filename", "")

    # Skip attachments
    if filename:
        return

    if sub_parts:
        for sub in sub_parts:
            _collect_parts(sub, plain_parts, html_parts)
        return

    data: str = body.get("data", "")
    if not data:
        return

    decoded = _decode_base64url(data)

    if mime_type == "text/plain":
        plain_parts.append(decoded)
    elif mime_type == "text/html":
        html_parts.append(decoded)


# ---------------------------------------------------------------------------
# Thread parser
# ---------------------------------------------------------------------------

def _extract_headers(raw_headers: list[dict]) -> dict[str, str]:
    """Convert the Gmail API header list to a name→value dict.

    When the same header appears multiple times (e.g. ``Received``), the
    last value wins – callers that need all values should work with the raw
    list directly.
    """
    return {h["name"]: h["value"] for h in raw_headers}


def _parse_timestamp(headers: dict[str, str]) -> datetime:
    """Return a timezone-aware UTC datetime from the ``Date`` header.

    Falls back to the Unix epoch on parse failure so the pipeline never
    crashes on a malformed header.
    """
    date_str = headers.get("Date", "")
    if date_str:
        try:
            dt = parsedate_to_datetime(date_str)
            return dt.astimezone(timezone.utc)
        except Exception:  # noqa: BLE001
            pass
    return datetime.fromtimestamp(0, tz=timezone.utc)


def parse_raw_thread(raw_thread: dict) -> EmailThread:
    """Convert a raw Gmail API thread object into a typed ``EmailThread``.

    Args:
        raw_thread: The dict returned by
            ``users.threads.get(format="full")``.

    Returns:
        An ``EmailThread`` with messages ordered oldest-first and bodies
        cleaned via :func:`clean_message_body`.
    """
    thread_id: str = raw_thread.get("id", "")
    raw_messages: list[dict] = raw_thread.get("messages", [])

    messages: list[EmailMessage] = []

    for raw_msg in raw_messages:
        msg_id: str = raw_msg.get("id", "")
        payload: dict = raw_msg.get("payload", {})
        raw_headers: list[dict] = payload.get("headers", [])
        headers = _extract_headers(raw_headers)

        timestamp = _parse_timestamp(headers)
        sender = headers.get("From", "")
        subject = headers.get("Subject", "")

        # Collect To + Cc into recipients
        to_raw = headers.get("To", "")
        cc_raw = headers.get("Cc", "")
        recipients: list[str] = [
            addr.strip()
            for addr in (to_raw + ("," if to_raw and cc_raw else "") + cc_raw).split(",")
            if addr.strip()
        ]

        body_text = clean_message_body(payload)

        messages.append(
            EmailMessage(
                message_id=msg_id,
                thread_id=thread_id,
                sender=sender,
                recipients=recipients,
                timestamp=timestamp,
                subject=subject,
                headers=headers,
                body_text=body_text,
            )
        )

    # Ensure oldest-first order (Gmail usually returns them this way, but
    # the API does not guarantee it)
    messages.sort(key=lambda m: m.timestamp)

    subject = messages[0].subject if messages else ""

    return EmailThread(thread_id=thread_id, messages=messages, subject=subject)
