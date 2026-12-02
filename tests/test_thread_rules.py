"""Tests for MIME parsing, turn-state classification, metrics, and SQLite storage."""

from __future__ import annotations

import base64
from datetime import datetime, timezone

import pytest

from src.models import EmailMessage, EmailThread, WindowMetrics
from src.processing.parser import clean_message_body, parse_raw_thread
from src.processing.thread_rules import (
    AUTOMATED_NOISE,
    AWAITING_THEIR_REPLY,
    NEEDS_USER_REPLY,
    classify_thread_turn,
    compute_window_metrics,
)
from src.storage.sqlite_store import SQLiteStore, ThreadRepository
from tests.fixtures.threads import (
    USER_EMAIL,
    html_only_thread,
    multi_turn_thread,
    newsletter_thread,
    noreply_thread,
    resolved_thread,
    unanswered_sent_thread,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).rstrip(b"=").decode()


def _thread_from_fixture(fixture_fn) -> EmailThread:
    return parse_raw_thread(fixture_fn())


# ---------------------------------------------------------------------------
# MIME body parser
# ---------------------------------------------------------------------------

class TestCleanMessageBody:
    """Unit tests for src.processing.parser.clean_message_body."""

    def test_plain_text_decoded(self):
        """Simple text/plain body is decoded and returned as-is."""
        payload = {
            "mimeType": "text/plain",
            "headers": [],
            "body": {"data": _b64("Hello, world!")},
        }
        assert clean_message_body(payload) == "Hello, world!"

    def test_html_fallback_strips_tags(self):
        """HTML-only payload returns tag-stripped plain text."""
        html = "<p>Hello <b>World</b>!</p>"
        payload = {
            "mimeType": "text/html",
            "headers": [],
            "body": {"data": _b64(html)},
        }
        result = clean_message_body(payload)
        assert "Hello" in result
        assert "World" in result
        assert "<" not in result  # tags stripped

    def test_prefers_plain_over_html(self):
        """When both text/plain and text/html parts exist, plain wins."""
        payload = {
            "mimeType": "multipart/alternative",
            "headers": [],
            "body": {},
            "parts": [
                {
                    "mimeType": "text/plain",
                    "headers": [],
                    "body": {"data": _b64("Plain text version")},
                },
                {
                    "mimeType": "text/html",
                    "headers": [],
                    "body": {"data": _b64("<p>HTML version</p>")},
                },
            ],
        }
        result = clean_message_body(payload)
        assert "Plain text version" in result
        assert "HTML version" not in result

    def test_reply_attribution_stripped(self):
        """'On ... wrote:' attribution line and everything after is removed."""
        body = (
            "This is my reply.\n\n"
            "On Sat, 01 Jun 2024 at 09:00, Alice <alice@example.com> wrote:\n"
            "> Original message text here.\n"
        )
        payload = {
            "mimeType": "text/plain",
            "headers": [],
            "body": {"data": _b64(body)},
        }
        result = clean_message_body(payload)
        assert "This is my reply" in result
        assert "wrote:" not in result
        assert "> Original message text" not in result

    def test_quoted_lines_stripped(self):
        """Lines beginning with '>' are removed even without an attribution line."""
        body = "My text.\n> Quoted line 1.\n> Quoted line 2.\nMy continuation."
        payload = {
            "mimeType": "text/plain",
            "headers": [],
            "body": {"data": _b64(body)},
        }
        result = clean_message_body(payload)
        assert "Quoted line" not in result
        assert "My text" in result
        assert "My continuation" in result

    def test_empty_payload_returns_empty_string(self):
        """A payload with no body data returns an empty string without raising."""
        payload = {"mimeType": "text/plain", "headers": [], "body": {}}
        assert clean_message_body(payload) == ""

    def test_attachment_part_skipped(self):
        """Parts with a non-empty filename are skipped."""
        payload = {
            "mimeType": "multipart/mixed",
            "headers": [],
            "body": {},
            "parts": [
                {
                    "mimeType": "text/plain",
                    "headers": [],
                    "body": {"data": _b64("See attachment.")},
                },
                {
                    "mimeType": "application/pdf",
                    "filename": "report.pdf",
                    "headers": [],
                    "body": {"data": _b64("binary")},
                },
            ],
        }
        result = clean_message_body(payload)
        assert "See attachment" in result
        assert "binary" not in result

    def test_nested_multipart_decoded(self):
        """Nested multipart/alternative inside multipart/mixed is decoded."""
        payload = {
            "mimeType": "multipart/mixed",
            "headers": [],
            "body": {},
            "parts": [
                {
                    "mimeType": "multipart/alternative",
                    "headers": [],
                    "body": {},
                    "parts": [
                        {
                            "mimeType": "text/plain",
                            "headers": [],
                            "body": {"data": _b64("Deeply nested text.")},
                        }
                    ],
                }
            ],
        }
        result = clean_message_body(payload)
        assert "Deeply nested text" in result

    def test_html_only_fixture_parsed(self):
        """Full html_only_thread fixture body is parsed without error."""
        thread = _thread_from_fixture(html_only_thread)
        assert len(thread.messages) == 1
        body = thread.messages[0].body_text
        assert "Hello" in body
        assert "HTML-only email" in body
        assert "<" not in body

    def test_multi_turn_quote_stripped(self):
        """multi_turn_thread last message has its quoted chain stripped."""
        thread = _thread_from_fixture(multi_turn_thread)
        last = thread.messages[-1]
        # The clean content must survive
        assert "Friday" in last.body_text
        # The attribution line and quoted lines must be gone
        assert "wrote:" not in last.body_text
        assert "> I'm free Thursday" not in last.body_text


# ---------------------------------------------------------------------------
# Thread parser (parse_raw_thread)
# ---------------------------------------------------------------------------

class TestParseRawThread:
    """Tests for src.processing.parser.parse_raw_thread."""

    def test_messages_sorted_oldest_first(self):
        """Messages are ordered by ascending timestamp regardless of API order."""
        raw = multi_turn_thread()
        # Reverse the message list to simulate an out-of-order API response
        raw["messages"] = list(reversed(raw["messages"]))
        thread = parse_raw_thread(raw)
        timestamps = [m.timestamp for m in thread.messages]
        assert timestamps == sorted(timestamps)

    def test_thread_subject_from_first_message(self):
        """Thread subject is taken from the chronologically first message."""
        thread = _thread_from_fixture(unanswered_sent_thread)
        assert thread.subject == "Project update"

    def test_sender_extracted(self):
        """sender field is populated from the From header."""
        thread = _thread_from_fixture(resolved_thread)
        assert USER_EMAIL in thread.messages[0].sender

    def test_recipients_populated(self):
        """recipients list contains the To address."""
        thread = _thread_from_fixture(resolved_thread)
        assert any("contact@example.com" in r for r in thread.messages[0].recipients)

    def test_empty_thread_returns_empty_messages(self):
        """A thread with no messages is handled gracefully."""
        raw = {"id": "empty_001", "messages": []}
        thread = parse_raw_thread(raw)
        assert thread.thread_id == "empty_001"
        assert thread.messages == []


# ---------------------------------------------------------------------------
# Turn-state classification
# ---------------------------------------------------------------------------

class TestClassifyThreadTurn:
    """Tests for src.processing.thread_rules.classify_thread_turn."""

    def test_awaiting_their_reply(self):
        """User sent the last message → AWAITING_THEIR_REPLY."""
        thread = _thread_from_fixture(unanswered_sent_thread)
        assert classify_thread_turn(thread, USER_EMAIL) == AWAITING_THEIR_REPLY

    def test_needs_user_reply(self):
        """Contact sent the last message → NEEDS_USER_REPLY."""
        thread = _thread_from_fixture(resolved_thread)
        assert classify_thread_turn(thread, USER_EMAIL) == NEEDS_USER_REPLY

    def test_newsletter_is_automated_noise(self):
        """List-Unsubscribe header → AUTOMATED_NOISE."""
        thread = _thread_from_fixture(newsletter_thread)
        assert classify_thread_turn(thread, USER_EMAIL) == AUTOMATED_NOISE

    def test_noreply_sender_is_automated_noise(self):
        """noreply sender pattern → AUTOMATED_NOISE."""
        thread = _thread_from_fixture(noreply_thread)
        assert classify_thread_turn(thread, USER_EMAIL) == AUTOMATED_NOISE

    def test_precedence_bulk_is_automated_noise(self):
        """Precedence: bulk header → AUTOMATED_NOISE."""
        thread = _thread_from_fixture(newsletter_thread)
        # newsletter_thread has both List-Unsubscribe and Precedence: bulk
        assert classify_thread_turn(thread, USER_EMAIL) == AUTOMATED_NOISE

    def test_empty_thread_is_automated_noise(self):
        """Empty thread has no meaningful state → AUTOMATED_NOISE."""
        empty = EmailThread(thread_id="empty", messages=[], subject="")
        assert classify_thread_turn(empty, USER_EMAIL) == AUTOMATED_NOISE

    def test_case_insensitive_email_comparison(self):
        """Email comparison is case-insensitive."""
        thread = _thread_from_fixture(unanswered_sent_thread)
        assert classify_thread_turn(thread, USER_EMAIL.upper()) == AWAITING_THEIR_REPLY

    def test_multi_turn_last_sender_wins(self):
        """In a multi-turn thread the last sender determines the state."""
        thread = _thread_from_fixture(multi_turn_thread)
        # Last message is from USER_EMAIL (msg_044)
        assert classify_thread_turn(thread, USER_EMAIL) == AWAITING_THEIR_REPLY


# ---------------------------------------------------------------------------
# Window metrics
# ---------------------------------------------------------------------------

class TestComputeWindowMetrics:
    """Tests for src.processing.thread_rules.compute_window_metrics."""

    def test_sent_received_counts(self):
        """Sent and received counts are correct for the unanswered_sent thread."""
        thread = _thread_from_fixture(unanswered_sent_thread)
        metrics = compute_window_metrics([thread], USER_EMAIL, lookback_hours=24)
        # msg_001: received; msg_002: sent
        assert metrics.sent_count == 1
        assert metrics.received_count == 1

    def test_thread_count(self):
        """thread_count matches the number of distinct active threads."""
        t1 = _thread_from_fixture(unanswered_sent_thread)
        t2 = _thread_from_fixture(resolved_thread)
        metrics = compute_window_metrics([t1, t2], USER_EMAIL, lookback_hours=24)
        assert metrics.thread_count == 2

    def test_newsletter_counts_as_received(self):
        """Newsletter messages are counted as received (classification is separate)."""
        thread = _thread_from_fixture(newsletter_thread)
        metrics = compute_window_metrics([thread], USER_EMAIL, lookback_hours=24)
        assert metrics.received_count == 1
        assert metrics.sent_count == 0

    def test_multi_turn_exact_counts(self):
        """multi_turn_thread has 3 sent and 2 received messages."""
        thread = _thread_from_fixture(multi_turn_thread)
        metrics = compute_window_metrics([thread], USER_EMAIL, lookback_hours=24)
        # msg_040 sent, msg_041 received, msg_042 sent, msg_043 received, msg_044 sent
        assert metrics.sent_count == 3
        assert metrics.received_count == 2

    def test_empty_threads_list(self):
        """Empty thread list produces zero counts without error."""
        metrics = compute_window_metrics([], USER_EMAIL, lookback_hours=24)
        assert metrics.sent_count == 0
        assert metrics.received_count == 0
        assert metrics.thread_count == 0

    def test_window_start_is_before_window_end(self):
        """window_start is strictly before window_end."""
        metrics = compute_window_metrics([], USER_EMAIL, lookback_hours=24)
        assert metrics.window_start < metrics.window_end

    def test_messages_outside_window_excluded(self):
        """Messages whose timestamps fall before the lookback window are ignored."""
        # Using lookback_hours=0 means now minus 0 hours; all fixture messages
        # (from 2024) are outside the window for a test running in 2026.
        t1 = _thread_from_fixture(unanswered_sent_thread)
        metrics = compute_window_metrics([t1], USER_EMAIL, lookback_hours=0)
        assert metrics.sent_count == 0
        assert metrics.received_count == 0
        assert metrics.thread_count == 0


# ---------------------------------------------------------------------------
# SQLite repository
# ---------------------------------------------------------------------------

class TestSQLiteStore:
    """Tests for src.storage.sqlite_store.SQLiteStore."""

    @pytest.fixture()
    def store(self) -> SQLiteStore:
        """In-memory SQLiteStore for fast, isolated tests."""
        with SQLiteStore(":memory:") as s:
            yield s

    # Thread state -----------------------------------------------------------

    def test_save_and_get_thread_state(self, store: SQLiteStore):
        """save_thread_state persists and get_thread_state retrieves it."""
        store.save_thread_state("t1", NEEDS_USER_REPLY)
        assert store.get_thread_state("t1") == NEEDS_USER_REPLY

    def test_get_unknown_thread_returns_none(self, store: SQLiteStore):
        """get_thread_state returns None for an unknown thread_id."""
        assert store.get_thread_state("does_not_exist") is None

    def test_upsert_updates_existing_state(self, store: SQLiteStore):
        """Saving a state twice updates to the latest value."""
        store.save_thread_state("t1", NEEDS_USER_REPLY)
        store.save_thread_state("t1", AWAITING_THEIR_REPLY)
        assert store.get_thread_state("t1") == AWAITING_THEIR_REPLY

    def test_list_threads_by_state(self, store: SQLiteStore):
        """list_threads_by_state returns only threads with the requested state."""
        store.save_thread_state("t1", NEEDS_USER_REPLY)
        store.save_thread_state("t2", NEEDS_USER_REPLY)
        store.save_thread_state("t3", AWAITING_THEIR_REPLY)

        needs_reply = store.list_threads_by_state(NEEDS_USER_REPLY)
        assert set(needs_reply) == {"t1", "t2"}

        awaiting = store.list_threads_by_state(AWAITING_THEIR_REPLY)
        assert awaiting == ["t3"]

    def test_list_empty_state_returns_empty_list(self, store: SQLiteStore):
        """list_threads_by_state returns [] when no threads have that state."""
        result = store.list_threads_by_state(AUTOMATED_NOISE)
        assert result == []

    # Window metrics ---------------------------------------------------------

    def test_save_and_get_window_metrics(self, store: SQLiteStore):
        """save_window_metrics persists and get_window_metrics retrieves it."""
        metrics = compute_window_metrics([], USER_EMAIL, lookback_hours=24)
        store.save_window_metrics(metrics)
        retrieved = store.get_window_metrics(metrics.window_start)
        assert retrieved is not None
        assert retrieved.sent_count == metrics.sent_count
        assert retrieved.received_count == metrics.received_count
        assert retrieved.thread_count == metrics.thread_count

    def test_get_missing_metrics_returns_none(self, store: SQLiteStore):
        """get_window_metrics returns None for an unknown window_start."""
        far_future = datetime(2099, 1, 1, tzinfo=timezone.utc)
        assert store.get_window_metrics(far_future) is None

    def test_upsert_metrics_updates_existing(self, store: SQLiteStore):
        """Saving metrics twice for the same window_start updates the record."""
        m1 = WindowMetrics(
            window_start=datetime(2024, 6, 1, tzinfo=timezone.utc),
            window_end=datetime(2024, 6, 2, tzinfo=timezone.utc),
            sent_count=1,
            received_count=2,
            thread_count=1,
        )
        m2 = m1.model_copy(update={"sent_count": 5, "received_count": 10})
        store.save_window_metrics(m1)
        store.save_window_metrics(m2)
        retrieved = store.get_window_metrics(m1.window_start)
        assert retrieved is not None
        assert retrieved.sent_count == 5
        assert retrieved.received_count == 10

    # Protocol compliance ----------------------------------------------------

    def test_sqlite_store_satisfies_protocol(self, store: SQLiteStore):
        """SQLiteStore is structurally compatible with ThreadRepository Protocol."""
        assert isinstance(store, ThreadRepository)
