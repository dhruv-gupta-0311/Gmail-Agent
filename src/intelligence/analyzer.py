"""Amazon Bedrock structured thread intelligence engine.

Design notes
------------

Constrained JSON decoding via ``outputConfig``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Bedrock's ``converse()`` API accepts an ``outputConfig`` block that pins the
token sampler to a JSON schema.  Every emitted token must keep the output
valid against that schema, so the response is structurally correct before it
reaches Python.  This eliminates the 3–8% parse-failure rate of prompt-only
approaches (markdown fences, trailing commas, prose preambles) and the
overhead of tool-calling hacks.

``"additionalProperties": false`` is set recursively on every ``object``
definition in the schema.  Without it the constrained decoder permits the
model to append extra keys (e.g. ``"confidence": 0.9``).  Those keys are
silently dropped by Pydantic, but their presence signals schema drift and
wastes tokens on content the pipeline never reads.

Bypassing Bedrock for ``AUTOMATED_NOISE``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Newsletters, CI notifications, and mailing-list digests are already
classified deterministically in the rules layer.  Sending them to Bedrock
spends real tokens to learn ``priority="Low"`` and ``action_required=False``
— conclusions the rules already reached for free.  Skipping the API call
for every ``AUTOMATED_NOISE`` thread cuts token spend proportionally to the
noise fraction of the inbox (often 40–60%) and removes those threads as
sources of API latency.

``evidence_quote`` as a hallucination anchor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
LLMs readily invent plausible deadlines ("by end of week") when none appear
in the text.  The system prompt forbids populating ``deadline`` without a
verbatim ``evidence_quote`` lifted from the thread body.  This turns a
silent hallucination into an auditable mismatch: downstream code can verify
that ``evidence_quote`` actually appears in the concatenated body text,
converting a trust problem into a simple ``in`` check.
"""

from __future__ import annotations

import copy
import json
import logging

import botocore.exceptions

from src.models import EmailThread, ThreadIntelligence
from src.processing.thread_rules import AUTOMATED_NOISE

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Turn-state labels (re-imported for clarity at call sites)
# ---------------------------------------------------------------------------

_ACTIVE_STATES = {"NEEDS_USER_REPLY", "AWAITING_THEIR_REPLY"}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an email intelligence assistant.
Your task is to analyse a single email thread and return a structured JSON
object matching the schema you have been given.

Rules you must follow:
1. Set `deadline` to null unless the thread contains an explicit, unambiguous
   deadline stated in plain text (e.g. "please reply by Friday 5 pm").
2. If you set `deadline` to anything other than null, you MUST also populate
   `evidence_quote` with the exact verbatim sentence or phrase from the
   thread that contains the deadline. Copy it character-for-character.
3. If there is no explicit deadline, both `deadline` and `evidence_quote`
   must be null.
4. `summary` must be one or two sentences only. Do not exceed two sentences.
5. Do not invent information that is not present in the thread.
6. `action_owner` must be "None" (the string) when `action_required` is false.
"""

# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

def _set_additional_properties_false(schema: dict) -> dict:
    """Return a deep copy of *schema* with ``additionalProperties: false``
    set recursively on every ``object`` node.

    Bedrock's constrained decoder uses ``additionalProperties`` to decide
    which keys the model is allowed to emit.  Without this guard the model
    can append arbitrary keys that drift from the agreed contract.

    The function also inlines ``$defs`` / ``$ref`` references so Bedrock
    receives a fully self-contained schema with no unresolved references.
    """
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def _resolve_refs(node: object) -> object:
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_key = node["$ref"].split("/")[-1]
            resolved = copy.deepcopy(defs.get(ref_key, {}))
            # Merge any sibling keys from the $ref node (e.g. description)
            for k, v in node.items():
                if k != "$ref":
                    resolved[k] = v
            return _resolve_refs(resolved)
        return {k: _resolve_refs(v) for k, v in node.items()}

    schema = _resolve_refs(schema)  # type: ignore[assignment]

    def _walk(node: object) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            node.setdefault("additionalProperties", False)
            node["additionalProperties"] = False
        for value in node.values():
            if isinstance(value, dict):
                _walk(value)
            elif isinstance(value, list):
                for item in value:
                    _walk(item)

    _walk(schema)
    return schema  # type: ignore[return-value]


def build_bedrock_json_schema(model_cls: type) -> dict:
    """Convert a Pydantic model's JSON schema into a Bedrock-compliant schema.

    Steps:
    1. Generate the standard Pydantic v2 JSON schema.
    2. Inline all ``$defs`` / ``$ref`` references.
    3. Recursively set ``"additionalProperties": false`` on every object node.

    Args:
        model_cls: A Pydantic ``BaseModel`` subclass.

    Returns:
        A dict suitable for use as the ``jsonSchema`` value in Bedrock's
        ``outputConfig.textFormat.structure``.
    """
    raw = model_cls.model_json_schema()
    return _set_additional_properties_false(raw)


# ---------------------------------------------------------------------------
# Thread text builder
# ---------------------------------------------------------------------------

def _build_thread_text(thread: EmailThread) -> str:
    """Render an EmailThread as plain text for the Bedrock prompt."""
    lines: list[str] = [f"Subject: {thread.subject}", ""]
    for msg in thread.messages:
        lines.append(f"From: {msg.sender}")
        lines.append(f"Date: {msg.timestamp.isoformat()}")
        lines.append(f"To: {', '.join(msg.recipients)}")
        lines.append("")
        lines.append(msg.body_text or "(no body)")
        lines.append("---")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------

def _deterministic_intelligence(
    thread: EmailThread,
    turn_state: str,
) -> ThreadIntelligence:
    """Return a safe, deterministic ``ThreadIntelligence`` without an API call.

    Used for ``AUTOMATED_NOISE`` threads and as a fallback on API errors.
    """
    if turn_state == AUTOMATED_NOISE:
        category: str = "Notification"
        # Refine to Newsletter if the subject or sender hints at it
        subject_lower = thread.subject.lower()
        if any(w in subject_lower for w in ("newsletter", "digest", "weekly", "monthly")):
            category = "Newsletter"
        return ThreadIntelligence(
            thread_id=thread.thread_id,
            subject=thread.subject,
            category=category,  # type: ignore[arg-type]
            priority="Low",
            summary="Automated message; no action required.",
            action_required=False,
            action_owner="None",
            deadline=None,
            evidence_quote=None,
        )

    # Generic fallback for API errors on active threads
    return ThreadIntelligence(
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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_thread(
    bedrock_client,
    thread: EmailThread,
    turn_state: str,
    model_id: str,
) -> ThreadIntelligence:
    """Analyse a single email thread and return structured intelligence.

    For ``AUTOMATED_NOISE`` threads the function returns a deterministic
    result immediately with zero API calls.

    For active threads (``NEEDS_USER_REPLY`` / ``AWAITING_THEIR_REPLY``) the
    function calls ``bedrock_client.converse()`` with constrained JSON
    decoding, validates the response into a ``ThreadIntelligence`` object,
    and falls back gracefully on ``ClientError`` or unexpected stop reasons.

    Args:
        bedrock_client: A ``boto3`` Bedrock Runtime client
            (``boto3.client("bedrock-runtime", region_name=...)``)
        thread: Parsed and cleaned ``EmailThread``.
        turn_state: One of ``NEEDS_USER_REPLY``, ``AWAITING_THEIR_REPLY``,
            or ``AUTOMATED_NOISE``.
        model_id: Bedrock model identifier string.

    Returns:
        A validated ``ThreadIntelligence`` instance.
    """
    # --- Fast path: skip API for noise ------------------------------------
    if turn_state == AUTOMATED_NOISE:
        return _deterministic_intelligence(thread, turn_state)

    thread_text = _build_thread_text(thread)
    json_schema = build_bedrock_json_schema(ThreadIntelligence)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "text": (
                        f"Analyse the following email thread and return a JSON object "
                        f"matching the schema.\n\nTurn state: {turn_state}\n\n"
                        f"{thread_text}"
                    )
                }
            ],
        }
    ]

    try:
        response = bedrock_client.converse(
            modelId=model_id,
            system=[{"text": _SYSTEM_PROMPT}],
            messages=messages,
            inferenceConfig={"maxTokens": 1024, "temperature": 0.0},
            outputConfig={
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "schema": json.dumps(json_schema),
                            "name": "ThreadIntelligence",
                            "description": "Structured email thread analysis",
                        },
                    },
                }
            },
        )
    except botocore.exceptions.ClientError as exc:
        logger.warning(
            "Bedrock ClientError for thread %s: %s — using fallback",
            thread.thread_id,
            exc,
        )
        return _deterministic_intelligence(thread, turn_state)

    stop_reason: str = response.get("stopReason", "")

    if stop_reason in ("refusal", "max_tokens"):
        logger.warning(
            "Bedrock stopReason=%r for thread %s — using fallback",
            stop_reason,
            thread.thread_id,
        )
        return _deterministic_intelligence(thread, turn_state)

    # Extract text from the response
    try:
        output_text: str = (
            response["output"]["message"]["content"][0]["text"]
        )
        raw_data = json.loads(output_text)
        # Inject thread_id and subject from our own data to prevent the model
        # from hallucinating different identifiers.
        raw_data["thread_id"] = thread.thread_id
        raw_data["subject"] = thread.subject
        return ThreadIntelligence.model_validate(raw_data)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to parse Bedrock response for thread %s: %s — using fallback",
            thread.thread_id,
            exc,
        )
        return _deterministic_intelligence(thread, turn_state)
