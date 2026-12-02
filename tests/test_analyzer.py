"""Unit tests for src.intelligence.analyzer."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import botocore.exceptions
import pytest

from src.intelligence.analyzer import (
    _deterministic_intelligence,
    _set_additional_properties_false,
    analyze_thread,
    build_bedrock_json_schema,
)
from src.models import ThreadIntelligence
from src.processing.thread_rules import (
    AUTOMATED_NOISE,
    AWAITING_THEIR_REPLY,
    NEEDS_USER_REPLY,
)
from tests.fixtures.threads import (
    USER_EMAIL,
    newsletter_thread,
    resolved_thread,
    unanswered_sent_thread,
)
from src.processing.parser import parse_raw_thread

MODEL_ID = "in.anthropic.claude-haiku-4-5-20251001-v1:0"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _thread(fixture_fn):
    return parse_raw_thread(fixture_fn())


def _make_bedrock_response(payload: dict, stop_reason: str = "end_turn") -> dict:
    """Build a minimal converse() response dict."""
    return {
        "stopReason": stop_reason,
        "output": {
            "message": {
                "content": [{"text": json.dumps(payload)}]
            }
        },
    }


def _valid_intelligence_payload(thread_id: str, subject: str) -> dict:
    """Return a minimal valid ThreadIntelligence payload dict."""
    return {
        "thread_id": thread_id,
        "subject": subject,
        "category": "Work",
        "priority": "High",
        "summary": "Action needed on project update.",
        "action_required": True,
        "action_owner": "User",
        "deadline": "Friday 5pm",
        "evidence_quote": "please reply by Friday 5pm",
    }


# ---------------------------------------------------------------------------
# Schema helper tests
# ---------------------------------------------------------------------------

class TestBuildBedrockJsonSchema:
    """Tests for build_bedrock_json_schema and _set_additional_properties_false."""

    def test_top_level_object_has_additional_properties_false(self):
        schema = build_bedrock_json_schema(ThreadIntelligence)
        assert schema.get("additionalProperties") is False

    def test_nested_objects_have_additional_properties_false(self):
        """Every nested object node also has additionalProperties: false."""
        # Build a schema with explicit nesting
        nested = {
            "type": "object",
            "properties": {
                "inner": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                }
            },
        }
        result = _set_additional_properties_false(nested)
        assert result["additionalProperties"] is False
        assert result["properties"]["inner"]["additionalProperties"] is False

    def test_deeply_nested_objects(self):
        schema = {
            "type": "object",
            "properties": {
                "a": {
                    "type": "object",
                    "properties": {
                        "b": {
                            "type": "object",
                            "properties": {"c": {"type": "integer"}},
                        }
                    },
                }
            },
        }
        result = _set_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        assert result["properties"]["a"]["additionalProperties"] is False
        assert result["properties"]["a"]["properties"]["b"]["additionalProperties"] is False

    def test_defs_refs_inlined(self):
        """$ref references in the schema are resolved; $defs are removed."""
        schema = {
            "type": "object",
            "properties": {
                "item": {"$ref": "#/$defs/Item"},
            },
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                }
            },
        }
        result = _set_additional_properties_false(schema)
        assert "$defs" not in result
        assert "$ref" not in json.dumps(result)
        # The inlined node should have its own additionalProperties: false
        assert result["properties"]["item"]["additionalProperties"] is False

    def test_no_mutation_of_original(self):
        """The original schema dict is not mutated."""
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
        }
        original_copy = json.loads(json.dumps(schema))
        _set_additional_properties_false(schema)
        assert schema == original_copy

    def test_thread_intelligence_schema_has_required_fields(self):
        """The generated schema includes all ThreadIntelligence field names."""
        schema = build_bedrock_json_schema(ThreadIntelligence)
        expected_fields = {
            "thread_id", "subject", "category", "priority", "summary",
            "action_required", "action_owner", "deadline", "evidence_quote",
        }
        assert expected_fields.issubset(schema.get("properties", {}).keys())

    def test_non_object_nodes_unchanged(self):
        """String/integer/array nodes are not given additionalProperties."""
        schema = {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "count": {"type": "integer"},
            },
        }
        result = _set_additional_properties_false(schema)
        assert "additionalProperties" not in result["properties"]["tags"]
        assert "additionalProperties" not in result["properties"]["count"]


# ---------------------------------------------------------------------------
# AUTOMATED_NOISE bypass tests
# ---------------------------------------------------------------------------

class TestAutomatedNoiseFastPath:
    """Bedrock must never be called for AUTOMATED_NOISE threads."""

    def test_no_api_call_for_noise(self):
        client = MagicMock()
        thread = _thread(newsletter_thread)
        result = analyze_thread(client, thread, AUTOMATED_NOISE, MODEL_ID)
        client.converse.assert_not_called()
        assert isinstance(result, ThreadIntelligence)

    def test_noise_result_is_low_priority(self):
        client = MagicMock()
        thread = _thread(newsletter_thread)
        result = analyze_thread(client, thread, AUTOMATED_NOISE, MODEL_ID)
        assert result.priority == "Low"

    def test_noise_result_no_action_required(self):
        client = MagicMock()
        thread = _thread(newsletter_thread)
        result = analyze_thread(client, thread, AUTOMATED_NOISE, MODEL_ID)
        assert result.action_required is False

    def test_noise_result_no_deadline(self):
        client = MagicMock()
        thread = _thread(newsletter_thread)
        result = analyze_thread(client, thread, AUTOMATED_NOISE, MODEL_ID)
        assert result.deadline is None
        assert result.evidence_quote is None

    def test_noise_thread_id_preserved(self):
        client = MagicMock()
        thread = _thread(newsletter_thread)
        result = analyze_thread(client, thread, AUTOMATED_NOISE, MODEL_ID)
        assert result.thread_id == thread.thread_id

    def test_newsletter_subject_category(self):
        """A subject containing 'digest' is classified as Newsletter."""
        client = MagicMock()
        raw = newsletter_thread()
        # Give it a newsletter-y subject
        raw["messages"][0]["payload"]["headers"] = [
            h if h["name"] != "Subject" else {"name": "Subject", "value": "Weekly digest"}
            for h in raw["messages"][0]["payload"]["headers"]
        ]
        thread = parse_raw_thread(raw)
        result = analyze_thread(client, thread, AUTOMATED_NOISE, MODEL_ID)
        assert result.category == "Newsletter"


# ---------------------------------------------------------------------------
# Active thread Bedrock call tests
# ---------------------------------------------------------------------------

class TestActiveThreadAnalysis:
    """Bedrock converse() is called for NEEDS_USER_REPLY / AWAITING_THEIR_REPLY."""

    def test_converse_called_for_needs_reply(self):
        client = MagicMock()
        thread = _thread(resolved_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        client.converse.return_value = _make_bedrock_response(payload)
        analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        client.converse.assert_called_once()

    def test_converse_called_for_awaiting_reply(self):
        client = MagicMock()
        thread = _thread(unanswered_sent_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        client.converse.return_value = _make_bedrock_response(payload)
        analyze_thread(client, thread, AWAITING_THEIR_REPLY, MODEL_ID)
        client.converse.assert_called_once()

    def test_valid_response_parsed_into_model(self):
        client = MagicMock()
        thread = _thread(resolved_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        client.converse.return_value = _make_bedrock_response(payload)
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)
        assert result.thread_id == thread.thread_id
        assert result.priority == "High"
        assert result.action_required is True
        assert result.deadline == "Friday 5pm"
        assert result.evidence_quote == "please reply by Friday 5pm"

    def test_model_id_forwarded_to_converse(self):
        client = MagicMock()
        thread = _thread(resolved_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        client.converse.return_value = _make_bedrock_response(payload)
        analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        call_kwargs = client.converse.call_args
        assert call_kwargs.kwargs.get("modelId") == MODEL_ID

    def test_json_schema_in_output_config(self):
        """converse() must be called with outputConfig containing a jsonSchema."""
        client = MagicMock()
        thread = _thread(resolved_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        client.converse.return_value = _make_bedrock_response(payload)
        analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        call_kwargs = client.converse.call_args.kwargs
        output_cfg = call_kwargs.get("outputConfig", {})
        assert "textFormat" in output_cfg
        assert output_cfg["textFormat"]["type"] == "json_schema"
        json_schema_block = output_cfg["textFormat"]["structure"]["jsonSchema"]
        assert "jsonSchema" in output_cfg["textFormat"]["structure"]
        assert json_schema_block["name"] == "ThreadIntelligence"
        assert "schema" in json_schema_block
        # schema value must be a JSON string (not a dict)
        assert isinstance(json_schema_block["schema"], str)
        import json as _json
        parsed = _json.loads(json_schema_block["schema"])
        assert parsed.get("additionalProperties") is False

    def test_thread_id_overwritten_from_thread_object(self):
        """thread_id in the response is replaced with the canonical value."""
        client = MagicMock()
        thread = _thread(resolved_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        payload["thread_id"] = "MODEL_HALLUCINATED_ID"
        client.converse.return_value = _make_bedrock_response(payload)
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert result.thread_id == thread.thread_id

    def test_null_deadline_accepted(self):
        """A response with null deadline and null evidence_quote is valid."""
        client = MagicMock()
        thread = _thread(unanswered_sent_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        payload["deadline"] = None
        payload["evidence_quote"] = None
        client.converse.return_value = _make_bedrock_response(payload)
        result = analyze_thread(client, thread, AWAITING_THEIR_REPLY, MODEL_ID)
        assert result.deadline is None
        assert result.evidence_quote is None


# ---------------------------------------------------------------------------
# Error handling and fallback tests
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Graceful degradation on API errors and bad stop reasons."""

    def test_refusal_stop_reason_uses_fallback(self):
        client = MagicMock()
        thread = _thread(resolved_thread)
        client.converse.return_value = _make_bedrock_response({}, stop_reason="refusal")
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)
        assert result.thread_id == thread.thread_id

    def test_max_tokens_stop_reason_uses_fallback(self):
        client = MagicMock()
        thread = _thread(resolved_thread)
        client.converse.return_value = _make_bedrock_response({}, stop_reason="max_tokens")
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)

    def test_client_error_uses_fallback(self):
        client = MagicMock()
        thread = _thread(resolved_thread)
        client.converse.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
            "Converse",
        )
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)
        assert result.thread_id == thread.thread_id

    def test_client_error_fallback_has_safe_defaults(self):
        """The ClientError fallback returns medium-priority, action_required=True."""
        client = MagicMock()
        thread = _thread(resolved_thread)
        client.converse.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": "ServiceUnavailableException", "Message": ""}},
            "Converse",
        )
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert result.priority == "Medium"
        assert result.action_required is True
        assert result.deadline is None

    def test_malformed_json_response_uses_fallback(self):
        """If the model somehow returns unparseable text, fallback is used."""
        client = MagicMock()
        thread = _thread(resolved_thread)
        client.converse.return_value = {
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "not json at all"}]}},
        }
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)

    def test_invalid_enum_value_in_response_uses_fallback(self):
        """A response with an invalid enum value triggers Pydantic validation error → fallback."""
        client = MagicMock()
        thread = _thread(resolved_thread)
        payload = _valid_intelligence_payload(thread.thread_id, thread.subject)
        payload["priority"] = "CRITICAL"  # not a valid Literal
        client.converse.return_value = _make_bedrock_response(payload)
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)

    def test_no_crash_on_missing_output_key(self):
        """A response missing 'output' entirely uses the fallback without raising."""
        client = MagicMock()
        thread = _thread(resolved_thread)
        client.converse.return_value = {"stopReason": "end_turn"}
        result = analyze_thread(client, thread, NEEDS_USER_REPLY, MODEL_ID)
        assert isinstance(result, ThreadIntelligence)
