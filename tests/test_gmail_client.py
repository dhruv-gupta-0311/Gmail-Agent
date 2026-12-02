"""Unit tests for Gmail auth and thread-fetching logic."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from src.config import Settings
from src.gmail.auth import get_gmail_service, _SCOPES
from src.gmail.client import fetch_active_threads


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """Settings pointing at temporary paths so tests never touch real files."""
    return Settings(
        credentials_path=str(tmp_path / "credentials.json"),
        token_path=str(tmp_path / "token.json"),
        user_email="test@example.com",
        lookback_hours=24,
        db_path=str(tmp_path / "email_intel.db"),
    )


def _make_valid_creds(expired: bool = False, has_refresh: bool = True) -> MagicMock:
    """Return a mock Credentials object."""
    creds = MagicMock()
    creds.valid = not expired
    creds.expired = expired
    creds.refresh_token = "rt" if has_refresh else None
    return creds


# ---------------------------------------------------------------------------
# Auth tests
# ---------------------------------------------------------------------------

class TestGetGmailService:
    """Tests for src.gmail.auth.get_gmail_service."""

    # --- Scope enforcement -------------------------------------------------

    def test_readonly_scope_is_enforced(self, settings: Settings, tmp_path: Path):
        """build() is called with the loaded credentials when a valid token exists."""
        mock_creds = _make_valid_creds()
        mock_service = MagicMock()

        # Pre-create a token file so auth loads it rather than running the flow.
        token_path = Path(settings.token_path)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text("{}")

        with (
            patch("src.gmail.auth.Credentials.from_authorized_user_file", return_value=mock_creds),
            patch("src.gmail.auth.build", return_value=mock_service) as mock_build,
        ):
            result = get_gmail_service(settings)

        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is mock_service

    def test_flow_uses_readonly_scope(self, settings: Settings):
        """When no token exists, InstalledAppFlow must be initialised with gmail.readonly."""
        mock_creds = _make_valid_creds()
        mock_creds.to_json.return_value = "{}"  # must return a str for Path.write_text
        mock_flow = MagicMock()
        mock_flow.run_local_server.return_value = mock_creds

        with (
            patch("src.gmail.auth.InstalledAppFlow.from_client_secrets_file", return_value=mock_flow) as mock_factory,
            patch("src.gmail.auth.build"),
        ):
            get_gmail_service(settings)

        mock_factory.assert_called_once_with(settings.credentials_path, _SCOPES)
        assert _SCOPES == ["https://www.googleapis.com/auth/gmail.readonly"]

    # --- Token persistence -------------------------------------------------

    def test_new_token_is_persisted(self, settings: Settings, tmp_path: Path):
        """A token obtained via InstalledAppFlow must be written to token_path."""
        mock_creds = _make_valid_creds()
        mock_creds.to_json.return_value = json.dumps({"token": "abc"})
        mock_flow = MagicMock()
        mock_flow.run_local_server.return_value = mock_creds

        with (
            patch("src.gmail.auth.InstalledAppFlow.from_client_secrets_file", return_value=mock_flow),
            patch("src.gmail.auth.build"),
        ):
            get_gmail_service(settings)

        token_path = Path(settings.token_path)
        assert token_path.exists(), "token.json should have been written"
        saved = json.loads(token_path.read_text())
        assert saved["token"] == "abc"

    def test_refreshed_token_is_persisted(self, settings: Settings, tmp_path: Path):
        """An expired token that is refreshed in-place must be re-saved."""
        expired_creds = _make_valid_creds(expired=True, has_refresh=True)
        expired_creds.to_json.return_value = json.dumps({"token": "refreshed"})

        # Pre-create a token file so the loader branch executes
        token_path = Path(settings.token_path)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text("{}")

        with (
            patch("src.gmail.auth.Credentials.from_authorized_user_file", return_value=expired_creds),
            patch("src.gmail.auth.Request"),
            patch("src.gmail.auth.build"),
        ):
            get_gmail_service(settings)

        saved = json.loads(token_path.read_text())
        assert saved["token"] == "refreshed"

    def test_refresh_called_for_expired_token(self, settings: Settings, tmp_path: Path):
        """creds.refresh(Request()) must be invoked for an expired token with a refresh_token."""
        expired_creds = _make_valid_creds(expired=True, has_refresh=True)
        expired_creds.to_json.return_value = "{}"

        token_path = Path(settings.token_path)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text("{}")

        with (
            patch("src.gmail.auth.Credentials.from_authorized_user_file", return_value=expired_creds),
            patch("src.gmail.auth.Request") as mock_request_cls,
            patch("src.gmail.auth.build"),
        ):
            get_gmail_service(settings)

        expired_creds.refresh.assert_called_once_with(mock_request_cls())


# ---------------------------------------------------------------------------
# Client tests
# ---------------------------------------------------------------------------

def _build_mock_service(pages: list[list[dict]], threads: dict[str, dict]) -> MagicMock:
    """
    Build a fully mocked Gmail service resource.

    Args:
        pages: List of message-lists, one per paginated response.
               Each inner list contains dicts with at least ``threadId``.
        threads: Mapping of thread_id → thread payload returned by threads.get.
    """
    service = MagicMock()

    # messages().list() chain
    messages_resource = service.users.return_value.messages.return_value

    # Build page responses
    list_responses = []
    for i, page_messages in enumerate(pages):
        resp = {"messages": page_messages}
        if i < len(pages) - 1:
            resp["nextPageToken"] = f"page_token_{i + 1}"
        list_responses.append(resp)

    list_execute = MagicMock(side_effect=[r for r in list_responses])
    list_request = MagicMock()
    list_request.execute = list_execute
    messages_resource.list.return_value = list_request

    # threads().get() chain
    threads_resource = service.users.return_value.threads.return_value

    def _get_thread(userId, id, format):  # noqa: A002
        get_mock = MagicMock()
        get_mock.execute.return_value = threads.get(id, {"id": id, "messages": []})
        return get_mock

    threads_resource.get.side_effect = _get_thread

    return service


class TestFetchActiveThreads:
    """Tests for src.gmail.client.fetch_active_threads."""

    # --- Pagination --------------------------------------------------------

    def test_single_page(self):
        """Handles a single page with no nextPageToken."""
        pages = [[{"id": "m1", "threadId": "t1"}, {"id": "m2", "threadId": "t2"}]]
        thread_data = {
            "t1": {"id": "t1", "messages": [{"id": "m1"}]},
            "t2": {"id": "t2", "messages": [{"id": "m2"}]},
        }
        service = _build_mock_service(pages, thread_data)
        result = fetch_active_threads(service, lookback_hours=24)
        assert [t["id"] for t in result] == ["t1", "t2"]

    def test_multi_page_pagination(self):
        """All pages are consumed when nextPageToken is present."""
        pages = [
            [{"id": "m1", "threadId": "t1"}],
            [{"id": "m2", "threadId": "t2"}],
            [{"id": "m3", "threadId": "t3"}],
        ]
        thread_data = {f"t{i}": {"id": f"t{i}", "messages": []} for i in range(1, 4)}
        service = _build_mock_service(pages, thread_data)
        result = fetch_active_threads(service, lookback_hours=24)
        assert len(result) == 3
        assert [t["id"] for t in result] == ["t1", "t2", "t3"]

    # --- Deduplication -----------------------------------------------------

    def test_thread_id_deduplication(self):
        """Multiple messages in the same thread collapse to a single thread fetch."""
        pages = [
            [
                {"id": "m1", "threadId": "t1"},
                {"id": "m2", "threadId": "t1"},  # duplicate
                {"id": "m3", "threadId": "t2"},
            ]
        ]
        thread_data = {
            "t1": {"id": "t1", "messages": [{"id": "m1"}, {"id": "m2"}]},
            "t2": {"id": "t2", "messages": [{"id": "m3"}]},
        }
        service = _build_mock_service(pages, thread_data)
        result = fetch_active_threads(service, lookback_hours=24)
        assert len(result) == 2
        assert result[0]["id"] == "t1"
        assert result[1]["id"] == "t2"

    def test_deduplication_across_pages(self):
        """Duplicate threadIds across pages are collapsed to one fetch."""
        pages = [
            [{"id": "m1", "threadId": "t1"}],
            [{"id": "m2", "threadId": "t1"}, {"id": "m3", "threadId": "t2"}],
        ]
        thread_data = {
            "t1": {"id": "t1", "messages": []},
            "t2": {"id": "t2", "messages": []},
        }
        service = _build_mock_service(pages, thread_data)
        result = fetch_active_threads(service, lookback_hours=24)
        assert len(result) == 2

    def test_first_seen_order_preserved(self):
        """Thread order follows first appearance in the message listing."""
        pages = [
            [
                {"id": "m1", "threadId": "t2"},
                {"id": "m2", "threadId": "t1"},
                {"id": "m3", "threadId": "t3"},
                {"id": "m4", "threadId": "t1"},  # duplicate of t1
            ]
        ]
        thread_data = {f"t{i}": {"id": f"t{i}", "messages": []} for i in range(1, 4)}
        service = _build_mock_service(pages, thread_data)
        result = fetch_active_threads(service, lookback_hours=24)
        assert [t["id"] for t in result] == ["t2", "t1", "t3"]

    # --- Empty inbox -------------------------------------------------------

    def test_empty_inbox_returns_empty_list(self):
        """An empty message listing produces an empty result without errors."""
        pages = [{}]  # no "messages" key
        service = _build_mock_service(pages, {})
        result = fetch_active_threads(service, lookback_hours=24)
        assert result == []

    def test_empty_messages_list_in_response(self):
        """A response with an empty messages array produces an empty result."""
        pages = [[]]
        service = _build_mock_service(pages, {})
        result = fetch_active_threads(service, lookback_hours=24)
        assert result == []

    # --- Lookback filter ---------------------------------------------------

    def test_after_filter_uses_lookback_hours(self):
        """The 'after:<epoch>' query parameter reflects the lookback_hours argument."""
        import time

        pages = [[]]
        service = _build_mock_service(pages, {})

        with patch("src.gmail.client.time.time", return_value=1_000_000.0):
            fetch_active_threads(service, lookback_hours=6)

        expected_epoch = 1_000_000 - 6 * 3600
        call_kwargs = service.users.return_value.messages.return_value.list.call_args
        assert f"after:{expected_epoch}" in call_kwargs.kwargs.get("q", "")
