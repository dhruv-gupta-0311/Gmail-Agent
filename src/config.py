"""Application configuration loaded from environment / .env file."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated application settings.

    All values can be overridden via environment variables or a .env file
    placed at the project root.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Google OAuth credential files (local mode)
    credentials_path: str = "credentials/credentials.json"
    token_path: str = "credentials/token.json"

    # Gmail account to operate on (required)
    user_email: str

    # How far back to look for active threads
    lookback_hours: int = 24

    # SQLite database path (local mode)
    db_path: str = "data/email_intel.db"

    # AWS / Bedrock
    aws_region: str = "ap-south-1"
    bedrock_model_id: str = "in.anthropic.claude-haiku-4-5-20251001-v1:0"

    # ------------------------------------------------------------------ #
    # Cloud / serverless settings (all optional; only needed in Lambda)   #
    # ------------------------------------------------------------------ #

    # Which storage backend to use: "sqlite" (local) or "dynamodb" (cloud)
    storage_backend: Literal["sqlite", "dynamodb"] = "sqlite"

    # DynamoDB table name (required when storage_backend == "dynamodb")
    dynamodb_table_name: str | None = None

    # AWS Secrets Manager secret name holding credentials_json + token_json
    # (required in Lambda; not needed for local OAuth file-based flow)
    google_oauth_secret_name: str | None = None

    # SES delivery settings (optional; when absent the report is file-only)
    ses_sender_email: str | None = None
    ses_recipient_email: str | None = None
