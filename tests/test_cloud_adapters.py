"""Unit tests for the cloud-native AWS adapters and Lambda handler.

All boto3 calls are mocked; no live AWS endpoints are used.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, call, patch

import botocore.exceptions
import pytest

from src.models import WindowMetrics
from src.processing.thread_rules import (
    AUTOMATED_NOISE,
    AWAITING_THEIR_REPLY,
    NEEDS_USER_REPLY,
)
from src.storage.dynamodb_store import DynamoDBRepository, _metrics_pk, _thread_pk
from src.storage.sqlite_store import ThreadRepository
from tests.fixtures.threads import (
    USER_EMAIL,
    newsletter_thread,
    resolved_thread,
    unanswered_sent_thread,
)
from src.processing.parser import parse_raw_thread


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_metrics(
    received: int = 2,
    sent: int = 1,
    threads: int = 1,
) -> WindowMetrics:
    now = datetime.now(tz=timezone.utc)
    from datetime import timedelta
    return WindowMetrics(
        window_start=now - timedelta(hours=24),
        window_end=now,
        received_count=received,
        sent_count=sent,
        thread_count=threads,
    )


def _make_table_mock() -> MagicMock:
    """Return a minimal DynamoDB Table resource mock."""
    table = MagicMock()
    # Default: items don't exist
    table.get_item.return_value = {}
    table.put_item.return_value = {"ResponseMetadata": {"HTTPStatusCode": 200}}
    table.query.return_value = {"Items": []}
    return table


# ---------------------------------------------------------------------------
# DynamoDBRepository — Protocol compliance
# ---------------------------------------------------------------------------

class TestDynamoDBRepositoryProtocol:
    def test_satisfies_thread_repository_protocol(self):
        """DynamoDBRepository is structurally compatible with ThreadRepository."""
        repo = DynamoDBRepository(_make_table_mock())
        assert isinstance(repo, ThreadRepository)


# ---------------------------------------------------------------------------
# DynamoDBRepository — key mapping
# ---------------------------------------------------------------------------

class TestDynamoDBKeyMapping:
    def test_thread_pk_format(self):
        assert _thread_pk("abc123") == "THREAD#abc123"

    def test_metrics_pk_format(self):
        dt = datetime(2024, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
        assert _metrics_pk(dt) == "METRICS#2024-06-15"

    def test_save_thread_state_pk_sk(self):
        """put_item is called with PK=THREAD#<id> and SK=STATE."""
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        repo.save_thread_state("t1", NEEDS_USER_REPLY)
        item = table.put_item.call_args.kwargs["Item"]
        assert item["PK"] == "THREAD#t1"
        assert item["SK"] == "STATE"
        assert item["thread_id"] == "t1"
        assert item["turn_state"] == NEEDS_USER_REPLY
        assert item["GSI1PK"] == NEEDS_USER_REPLY

    def test_save_thread_state_has_ttl(self):
        """Saved thread items include a ttl attribute."""
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        repo.save_thread_state("t1", NEEDS_USER_REPLY)
        item = table.put_item.call_args.kwargs["Item"]
        assert "ttl" in item
        # ttl should be a future Unix epoch (> now)
        assert item["ttl"] > datetime.now(tz=timezone.utc).timestamp()

    def test_save_metrics_pk_sk(self):
        """put_item for metrics uses PK=METRICS#<date> and SK=METRICS."""
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        metrics = _make_metrics()
        repo.save_window_metrics(metrics)
        item = table.put_item.call_args.kwargs["Item"]
        expected_pk = _metrics_pk(metrics.window_start)
        assert item["PK"] == expected_pk
        assert item["SK"] == "METRICS"

    def test_save_metrics_has_ttl(self):
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        repo.save_window_metrics(_make_metrics())
        item = table.put_item.call_args.kwargs["Item"]
        assert "ttl" in item

    def test_get_thread_state_key(self):
        """get_item is called with the correct PK/SK."""
        table = _make_table_mock()
        table.get_item.return_value = {
            "Item": {"turn_state": NEEDS_USER_REPLY}
        }
        repo = DynamoDBRepository(table)
        result = repo.get_thread_state("t1")
        table.get_item.assert_called_once_with(
            Key={"PK": "THREAD#t1", "SK": "STATE"},
            ProjectionExpression="turn_state",
        )
        assert result == NEEDS_USER_REPLY

    def test_get_metrics_key(self):
        """get_item for metrics uses the correct PK/SK."""
        metrics = _make_metrics()
        table = _make_table_mock()
        table.get_item.return_value = {
            "Item": {"metrics_json": metrics.model_dump_json()}
        }
        repo = DynamoDBRepository(table)
        result = repo.get_window_metrics(metrics.window_start)
        table.get_item.assert_called_once_with(
            Key={"PK": _metrics_pk(metrics.window_start), "SK": "METRICS"},
            ProjectionExpression="metrics_json",
        )
        assert result is not None
        assert result.received_count == metrics.received_count


# ---------------------------------------------------------------------------
# DynamoDBRepository — CRUD behaviour
# ---------------------------------------------------------------------------

class TestDynamoDBRepositoryCRUD:
    def test_get_unknown_thread_returns_none(self):
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        assert repo.get_thread_state("does_not_exist") is None

    def test_get_unknown_metrics_returns_none(self):
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        result = repo.get_window_metrics(datetime(2099, 1, 1, tzinfo=timezone.utc))
        assert result is None

    def test_save_and_get_thread_state_roundtrip(self):
        """Saved state is returned on subsequent get."""
        table = _make_table_mock()
        # Simulate DynamoDB returning what was saved
        saved_item: dict = {}

        def _put_item(**kwargs):
            saved_item.update(kwargs["Item"])
            return {}

        def _get_item(**kwargs):
            if saved_item:
                return {"Item": {"turn_state": saved_item["turn_state"]}}
            return {}

        table.put_item.side_effect = _put_item
        table.get_item.side_effect = _get_item

        repo = DynamoDBRepository(table)
        repo.save_thread_state("t1", AWAITING_THEIR_REPLY)
        assert repo.get_thread_state("t1") == AWAITING_THEIR_REPLY

    def test_save_and_get_metrics_roundtrip(self):
        metrics = _make_metrics(received=5, sent=3, threads=2)
        table = _make_table_mock()
        saved_item: dict = {}

        def _put(**kwargs):
            saved_item.update(kwargs["Item"])

        def _get(**kwargs):
            if saved_item:
                return {"Item": {"metrics_json": saved_item["metrics_json"]}}
            return {}

        table.put_item.side_effect = _put
        table.get_item.side_effect = _get

        repo = DynamoDBRepository(table)
        repo.save_window_metrics(metrics)
        result = repo.get_window_metrics(metrics.window_start)
        assert result is not None
        assert result.received_count == 5
        assert result.sent_count == 3

    def test_list_threads_by_state_queries_gsi(self):
        """list_threads_by_state queries GSI1 with the correct key condition."""
        table = _make_table_mock()
        table.query.return_value = {
            "Items": [
                {"thread_id": "t1"},
                {"thread_id": "t2"},
            ]
        }
        repo = DynamoDBRepository(table, gsi_name="GSI1")
        result = repo.list_threads_by_state(NEEDS_USER_REPLY)
        assert set(result) == {"t1", "t2"}
        query_kwargs = table.query.call_args.kwargs
        assert query_kwargs["IndexName"] == "GSI1"

    def test_list_threads_empty_result(self):
        table = _make_table_mock()
        repo = DynamoDBRepository(table)
        result = repo.list_threads_by_state(AUTOMATED_NOISE)
        assert result == []

    def test_list_threads_pagination(self):
        """LastEvaluatedKey is followed until exhausted."""
        table = _make_table_mock()
        table.query.side_effect = [
            {"Items": [{"thread_id": "t1"}], "LastEvaluatedKey": {"PK": "THREAD#t1"}},
            {"Items": [{"thread_id": "t2"}]},
        ]
        repo = DynamoDBRepository(table)
        result = repo.list_threads_by_state(NEEDS_USER_REPLY)
        assert set(result) == {"t1", "t2"}
        assert table.query.call_count == 2


# ---------------------------------------------------------------------------
# Secrets Manager OAuth provider
# ---------------------------------------------------------------------------

class TestGetGmailServiceFromSecrets:
    """Tests for src.gmail.secrets_auth.get_gmail_service_from_secrets."""

    def _make_secret(self, creds_json: str, token_json: str) -> str:
        return json.dumps({
            "credentials_json": creds_json,
            "token_json": token_json,
        })

    def _make_valid_token(self) -> str:
        return json.dumps({
            "token": "access_token_value",
            "refresh_token": "refresh_token_value",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "client_id_value",
            "client_secret": "client_secret_value",
            "scopes": ["https://www.googleapis.com/auth/gmail.readonly"],
        })

    def test_valid_token_no_refresh_needed(self):
        """When creds.valid, no refresh call and no write-back occurs."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        mock_creds = MagicMock()
        mock_creds.valid = True
        mock_creds.expired = False
        mock_creds.refresh_token = "rt"

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": self._make_secret("creds", self._make_valid_token())
        }
        mock_service = MagicMock()

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
            patch("src.gmail.secrets_auth.Credentials.from_authorized_user_info", return_value=mock_creds),
            patch("src.gmail.secrets_auth.build", return_value=mock_service),
        ):
            result = get_gmail_service_from_secrets("my-secret", "ap-south-1")

        mock_creds.refresh.assert_not_called()
        mock_secrets.put_secret_value.assert_not_called()
        assert result is mock_service

    def test_expired_token_refreshed_and_written_back(self):
        """Expired token is refreshed and written back to Secrets Manager."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        mock_creds = MagicMock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "rt"
        mock_creds.to_json.return_value = json.dumps({"token": "new_token"})

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": self._make_secret("creds", self._make_valid_token())
        }

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
            patch("src.gmail.secrets_auth.Credentials.from_authorized_user_info", return_value=mock_creds),
            patch("src.gmail.secrets_auth.Request"),
            patch("src.gmail.secrets_auth.build"),
        ):
            get_gmail_service_from_secrets("my-secret", "ap-south-1")

        mock_creds.refresh.assert_called_once()
        mock_secrets.put_secret_value.assert_called_once()

    def test_refresh_writes_updated_token_json(self):
        """The write-back includes the updated token_json string."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        new_token = json.dumps({"token": "new_access_token"})
        mock_creds = MagicMock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "rt"
        mock_creds.to_json.return_value = new_token

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": self._make_secret("original_creds", self._make_valid_token())
        }

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
            patch("src.gmail.secrets_auth.Credentials.from_authorized_user_info", return_value=mock_creds),
            patch("src.gmail.secrets_auth.Request"),
            patch("src.gmail.secrets_auth.build"),
        ):
            get_gmail_service_from_secrets("my-secret", "ap-south-1")

        put_call = mock_secrets.put_secret_value.call_args
        secret_string = json.loads(put_call.kwargs["SecretString"])
        # token_json must have been updated
        assert secret_string["token_json"] == new_token
        # credentials_json must be preserved
        assert secret_string["credentials_json"] == "original_creds"

    def test_missing_credentials_json_raises(self):
        """ValueError is raised when credentials_json is absent in the secret."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": json.dumps({"token_json": "{}"})
        }

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
        ):
            with pytest.raises(ValueError, match="credentials_json"):
                get_gmail_service_from_secrets("my-secret", "ap-south-1")

    def test_missing_token_json_raises(self):
        """ValueError is raised when token_json is absent in the secret."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": json.dumps({"credentials_json": "{}"})
        }

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
        ):
            with pytest.raises(ValueError, match="token_json"):
                get_gmail_service_from_secrets("my-secret", "ap-south-1")

    def test_no_refresh_token_raises(self):
        """ValueError is raised when token is invalid and no refresh_token exists."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        mock_creds = MagicMock()
        mock_creds.valid = False
        mock_creds.expired = False   # not expired, just invalid
        mock_creds.refresh_token = None

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": self._make_secret("creds", self._make_valid_token())
        }

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
            patch("src.gmail.secrets_auth.Credentials.from_authorized_user_info", return_value=mock_creds),
        ):
            with pytest.raises(ValueError, match="re-authorisation"):
                get_gmail_service_from_secrets("my-secret", "ap-south-1")

    def test_secrets_client_uses_correct_region(self):
        """boto3.client for secretsmanager is called with the given region."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets

        mock_creds = MagicMock()
        mock_creds.valid = True

        with (
            patch("src.gmail.secrets_auth.boto3.client") as mock_boto,
            patch("src.gmail.secrets_auth.Credentials.from_authorized_user_info", return_value=mock_creds),
            patch("src.gmail.secrets_auth.build"),
        ):
            mock_secrets = MagicMock()
            mock_boto.return_value = mock_secrets
            mock_secrets.get_secret_value.return_value = {
                "SecretString": self._make_secret("creds", self._make_valid_token())
            }
            get_gmail_service_from_secrets("my-secret", "eu-west-1")

        mock_boto.assert_called_once_with("secretsmanager", region_name="eu-west-1")

    def test_readonly_scope_enforced(self):
        """Gmail service is built with the gmail.readonly scope only."""
        from src.gmail.secrets_auth import get_gmail_service_from_secrets, _SCOPES

        assert _SCOPES == ["https://www.googleapis.com/auth/gmail.readonly"]

        mock_creds = MagicMock()
        mock_creds.valid = True

        mock_secrets = MagicMock()
        mock_secrets.get_secret_value.return_value = {
            "SecretString": self._make_secret("creds", self._make_valid_token())
        }

        with (
            patch("src.gmail.secrets_auth.boto3.client", return_value=mock_secrets),
            patch("src.gmail.secrets_auth.Credentials.from_authorized_user_info", return_value=mock_creds) as mock_from,
            patch("src.gmail.secrets_auth.build"),
        ):
            get_gmail_service_from_secrets("my-secret", "ap-south-1")

        _, called_scopes = mock_from.call_args.args
        assert called_scopes == _SCOPES


# ---------------------------------------------------------------------------
# SES sender
# ---------------------------------------------------------------------------

class TestSendDigestEmail:
    """Tests for src.reporting.ses_sender.send_digest_email."""

    def test_returns_message_id(self):
        from src.reporting.ses_sender import send_digest_email

        ses = MagicMock()
        ses.send_email.return_value = {"MessageId": "msg-001"}
        result = send_digest_email(ses, "sender@ex.com", "rcpt@ex.com", "Subject", "<h1>Hi</h1>", "Hi")
        assert result == "msg-001"

    def test_send_email_called_with_correct_addresses(self):
        from src.reporting.ses_sender import send_digest_email

        ses = MagicMock()
        ses.send_email.return_value = {"MessageId": "x"}
        send_digest_email(ses, "from@ex.com", "to@ex.com", "Sub", "<p>body</p>", "body")
        call_kwargs = ses.send_email.call_args.kwargs
        assert call_kwargs["FromEmailAddress"] == "from@ex.com"
        assert call_kwargs["Destination"] == {"ToAddresses": ["to@ex.com"]}

    def test_send_email_includes_html_and_text(self):
        from src.reporting.ses_sender import send_digest_email

        ses = MagicMock()
        ses.send_email.return_value = {"MessageId": "x"}
        send_digest_email(ses, "f@e.com", "t@e.com", "Sub", "<p>HTML</p>", "Plain text")
        body = ses.send_email.call_args.kwargs["Content"]["Simple"]["Body"]
        assert body["Html"]["Data"] == "<p>HTML</p>"
        assert body["Text"]["Data"] == "Plain text"

    def test_subject_forwarded(self):
        from src.reporting.ses_sender import send_digest_email

        ses = MagicMock()
        ses.send_email.return_value = {"MessageId": "x"}
        send_digest_email(ses, "f@e.com", "t@e.com", "My Subject", "h", "t")
        subject = ses.send_email.call_args.kwargs["Content"]["Simple"]["Subject"]["Data"]
        assert subject == "My Subject"

    def test_client_error_propagates(self):
        """ClientError from SES is not swallowed."""
        from src.reporting.ses_sender import send_digest_email

        ses = MagicMock()
        ses.send_email.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": "MessageRejected", "Message": "Email not verified"}},
            "SendEmail",
        )
        with pytest.raises(botocore.exceptions.ClientError):
            send_digest_email(ses, "f@e.com", "t@e.com", "Sub", "h", "t")


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def _make_valid_bedrock_response(thread_id: str, subject: str) -> dict:
    return {
        "stopReason": "end_turn",
        "output": {"message": {"content": [{"text": json.dumps({
            "thread_id": thread_id,
            "subject": subject,
            "category": "Work",
            "priority": "High",
            "summary": "Action needed. Please review.",
            "action_required": True,
            "action_owner": "User",
            "deadline": None,
            "evidence_quote": None,
        })}]}}
    }


def _make_gmail_service(raw_threads: list[dict]) -> MagicMock:
    service = MagicMock()
    seen: dict[str, None] = {}
    msgs = []
    for rt in raw_threads:
        for msg in rt.get("messages", []):
            tid = msg["threadId"]
            if tid not in seen:
                seen[tid] = None
                msgs.append({"id": msg["id"], "threadId": tid})
    list_resp = {"messages": msgs}
    list_req = MagicMock()
    list_req.execute.return_value = list_resp
    service.users.return_value.messages.return_value.list.return_value = list_req
    thread_map = {rt["id"]: rt for rt in raw_threads}

    def _get(userId, id, format):  # noqa: A002
        m = MagicMock()
        m.execute.return_value = thread_map.get(id, {"id": id, "messages": []})
        return m

    service.users.return_value.threads.return_value.get.side_effect = _get
    return service


class TestLambdaHandler:
    """Tests for src.lambda_handler.lambda_handler."""

    @pytest.fixture()
    def env_vars(self, monkeypatch):
        monkeypatch.setenv("STORAGE_BACKEND", "dynamodb")
        monkeypatch.setenv("DYNAMODB_TABLE_NAME", "EmailIntelState")
        monkeypatch.setenv("USER_EMAIL", USER_EMAIL)
        monkeypatch.setenv("LOOKBACK_HOURS", "24")
        monkeypatch.setenv("AWS_REGION", "ap-south-1")
        monkeypatch.setenv("BEDROCK_MODEL_ID", "test-model")
        monkeypatch.setenv("GOOGLE_OAUTH_SECRET_NAME", "gmail-oauth-secret")
        monkeypatch.setenv("SES_SENDER_EMAIL", "sender@example.com")
        monkeypatch.setenv("SES_RECIPIENT_EMAIL", "rcpt@example.com")

    def _run_handler(self, raw_threads, bedrock_response=None):
        gmail_svc = _make_gmail_service(raw_threads)
        bedrock_client = MagicMock()

        if bedrock_response:
            bedrock_client.converse.return_value = bedrock_response
        else:
            bedrock_client.converse.side_effect = lambda **kw: _make_valid_bedrock_response(
                "placeholder", "placeholder"
            )

        table = _make_table_mock()
        dynamodb_resource = MagicMock()
        dynamodb_resource.Table.return_value = table

        ses_client = MagicMock()
        ses_client.send_email.return_value = {"MessageId": "ses-msg-001"}

        def _boto3_client(service, **kwargs):
            if service == "bedrock-runtime":
                return bedrock_client
            if service == "sesv2":
                return ses_client
            return MagicMock()

        def _boto3_resource(service, **kwargs):
            if service == "dynamodb":
                return dynamodb_resource
            return MagicMock()

        from src.lambda_handler import lambda_handler

        with (
            patch("src.lambda_handler.get_gmail_service_from_secrets", return_value=gmail_svc),
            patch("src.lambda_handler.boto3.client", side_effect=_boto3_client),
            patch("src.lambda_handler.boto3.resource", side_effect=_boto3_resource),
            patch("src.lambda_handler.Path", side_effect=lambda p: __import__("pathlib").Path(p)),
        ):
            result = lambda_handler({}, MagicMock())

        return result, bedrock_client, ses_client, table

    def test_returns_200_on_success(self, env_vars):
        result, _, _, _ = self._run_handler([resolved_thread()])
        assert result["statusCode"] == 200

    def test_body_contains_metrics(self, env_vars):
        result, _, _, _ = self._run_handler([resolved_thread()])
        body = json.loads(result["body"])
        assert "metrics" in body
        assert "received" in body["metrics"]

    def test_body_contains_ses_message_id(self, env_vars):
        result, _, _, _ = self._run_handler([resolved_thread()])
        body = json.loads(result["body"])
        assert body["ses_message_id"] == "ses-msg-001"

    def test_ses_send_email_called(self, env_vars):
        _, _, ses_client, _ = self._run_handler([resolved_thread()])
        ses_client.send_email.assert_called_once()

    def test_ses_sender_and_recipient_from_settings(self, env_vars):
        _, _, ses_client, _ = self._run_handler([resolved_thread()])
        call_kwargs = ses_client.send_email.call_args.kwargs
        assert call_kwargs["FromEmailAddress"] == "sender@example.com"
        assert call_kwargs["Destination"] == {"ToAddresses": ["rcpt@example.com"]}

    def test_dynamodb_state_persisted(self, env_vars):
        _, _, _, table = self._run_handler([resolved_thread()])
        # At least one put_item call for the thread state
        assert table.put_item.call_count >= 1

    def test_no_bedrock_call_for_noise(self, env_vars):
        _, bedrock_client, _, _ = self._run_handler([newsletter_thread()])
        bedrock_client.converse.assert_not_called()

    def test_returns_500_on_missing_env(self, monkeypatch):
        """Missing required env vars produce a 500 response, not an exception."""
        # Clear required vars
        monkeypatch.setenv("STORAGE_BACKEND", "dynamodb")
        monkeypatch.setenv("DYNAMODB_TABLE_NAME", "")
        monkeypatch.setenv("USER_EMAIL", USER_EMAIL)
        monkeypatch.setenv("GOOGLE_OAUTH_SECRET_NAME", "")
        monkeypatch.setenv("SES_SENDER_EMAIL", "")
        monkeypatch.setenv("SES_RECIPIENT_EMAIL", "")
        monkeypatch.setenv("BEDROCK_MODEL_ID", "test-model")

        from src.lambda_handler import lambda_handler

        result = lambda_handler({}, MagicMock())
        assert result["statusCode"] == 500
        body = json.loads(result["body"])
        assert "error" in body

    def test_ses_client_error_returns_500(self, env_vars):
        """SES failure causes a 500 response without crashing the process."""
        gmail_svc = _make_gmail_service([resolved_thread()])
        bedrock_client = MagicMock()
        bedrock_client.converse.side_effect = lambda **kw: _make_valid_bedrock_response("x", "x")

        table = _make_table_mock()
        dynamodb_resource = MagicMock()
        dynamodb_resource.Table.return_value = table

        ses_client = MagicMock()
        ses_client.send_email.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": "MessageRejected", "Message": "Not verified"}},
            "SendEmail",
        )

        def _boto3_client(service, **kwargs):
            if service == "bedrock-runtime":
                return bedrock_client
            if service == "sesv2":
                return ses_client
            return MagicMock()

        def _boto3_resource(service, **kwargs):
            if service == "dynamodb":
                return dynamodb_resource
            return MagicMock()

        from src.lambda_handler import lambda_handler

        with (
            patch("src.lambda_handler.get_gmail_service_from_secrets", return_value=gmail_svc),
            patch("src.lambda_handler.boto3.client", side_effect=_boto3_client),
            patch("src.lambda_handler.boto3.resource", side_effect=_boto3_resource),
            patch("src.lambda_handler.Path", side_effect=lambda p: __import__("pathlib").Path(p)),
        ):
            result = lambda_handler({}, MagicMock())

        assert result["statusCode"] == 500

    def test_mixed_batch_all_fixtures(self, env_vars):
        """Full mixed batch completes with a 200 response."""
        from tests.fixtures.threads import (
            html_only_thread,
            multi_turn_thread,
        )
        raw = [
            unanswered_sent_thread(),
            resolved_thread(),
            newsletter_thread(),
            html_only_thread(),
            multi_turn_thread(),
        ]
        result, _, _, _ = self._run_handler(raw)
        assert result["statusCode"] == 200
