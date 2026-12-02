"""Application configuration loaded from environment / .env file."""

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

    # Google OAuth credential files
    credentials_path: str = "credentials/credentials.json"
    token_path: str = "credentials/token.json"

    # Gmail account to operate on (required)
    user_email: str

    # How far back to look for active threads
    lookback_hours: int = 24

    # SQLite database path
    db_path: str = "data/email_intel.db"

    # AWS / Bedrock
    aws_region: str = "ap-south-1"
    bedrock_model_id: str = "in.anthropic.claude-haiku-4-5-20251001-v1:0"
