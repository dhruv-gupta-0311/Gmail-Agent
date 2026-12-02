"""Core Pydantic v2 data models for the email intelligence pipeline."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class EmailMessage(BaseModel):
    """A single, normalized email message."""

    message_id: str = Field(..., description="RFC 2822 Message-ID header value")
    thread_id: str = Field(..., description="Gmail thread identifier")
    sender: str = Field(..., description="From address (display name + email)")
    recipients: list[str] = Field(
        default_factory=list,
        description="All To/Cc recipients",
    )
    timestamp: datetime = Field(..., description="Message date in UTC")
    subject: str = Field(default="", description="Email subject line")
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="Raw headers as a name→value mapping",
    )
    body_text: str = Field(
        default="",
        description="Plain-text body, HTML tags stripped",
    )


class EmailThread(BaseModel):
    """A Gmail conversation thread containing one or more messages."""

    thread_id: str = Field(..., description="Gmail thread identifier")
    messages: list[EmailMessage] = Field(
        default_factory=list,
        description="Messages ordered oldest-first",
    )
    subject: str = Field(
        default="",
        description="Subject of the first message in the thread",
    )

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def latest_timestamp(self) -> datetime | None:
        if not self.messages:
            return None
        return max(m.timestamp for m in self.messages)


class WindowMetrics(BaseModel):
    """Deterministic counts for a single analysis window."""

    window_start: datetime = Field(..., description="Inclusive start of the window (UTC)")
    window_end: datetime = Field(..., description="Exclusive end of the window (UTC)")
    sent_count: int = Field(
        default=0,
        ge=0,
        description="Number of messages sent by the account owner",
    )
    received_count: int = Field(
        default=0,
        ge=0,
        description="Number of messages received by the account owner",
    )
    thread_count: int = Field(
        default=0,
        ge=0,
        description="Number of distinct threads active in the window",
    )


# ---------------------------------------------------------------------------
# Bedrock intelligence output
# ---------------------------------------------------------------------------

class ThreadIntelligence(BaseModel):
    """Structured intelligence extracted from a single email thread by Bedrock.

    Every field that could vary based on thread content is constrained to a
    closed enum or a nullable type so the JSON schema passed to Bedrock's
    constrained decoder has no open-ended object values.
    """

    thread_id: str = Field(..., description="Gmail thread identifier")
    subject: str = Field(..., description="Thread subject line")

    category: Literal["Work", "Personal", "Finance", "Notification", "Newsletter"] = Field(
        ...,
        description="High-level category of the thread",
    )
    priority: Literal["High", "Medium", "Low"] = Field(
        ...,
        description="Urgency level based on content and context",
    )
    summary: str = Field(
        ...,
        description="One or two sentence summary of the thread. No more than two sentences.",
    )
    action_required: bool = Field(
        ...,
        description="True if any party needs to take a concrete action",
    )
    action_owner: Literal["User", "Counterparty", "None"] = Field(
        ...,
        description="Who owns the next action, or 'None' if no action is required",
    )
    deadline: str | None = Field(
        default=None,
        description=(
            "Explicit deadline mentioned in the thread (e.g. 'Friday 5pm'). "
            "Must be null unless evidence_quote is also populated."
        ),
    )
    evidence_quote: str | None = Field(
        default=None,
        description=(
            "Exact verbatim snippet from the thread body that supports the "
            "deadline or action. Must be null when deadline is null."
        ),
    )
