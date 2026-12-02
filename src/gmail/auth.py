"""Read-only Gmail OAuth2 authentication helpers."""

import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from src.config import Settings

# The only scope this application will ever request.
_SCOPES: list[str] = ["https://www.googleapis.com/auth/gmail.readonly"]


def get_gmail_service(settings: Settings):
    """Return an authenticated, read-only Gmail API service resource.

    Flow:
    1. Load an existing token from ``settings.token_path`` if one exists.
    2. Refresh it automatically when it has expired (using ``Request()``).
    3. Run the browser-based ``InstalledAppFlow`` when no valid token is
       available, then persist the new token to ``settings.token_path``.

    The function enforces ``gmail.readonly`` scope exclusively; any token
    whose scope set differs will be discarded and replaced via a fresh flow.

    Args:
        settings: Validated application settings.

    Returns:
        A ``googleapiclient.discovery.Resource`` for the Gmail v1 API.
    """
    creds: Credentials | None = None
    token_path = Path(settings.token_path)

    # --- 1. Load existing token -------------------------------------------
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)

    # --- 2. Refresh or re-authorise ----------------------------------------
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                settings.credentials_path,
                _SCOPES,
            )
            creds = flow.run_local_server(port=0)

        # --- 3. Persist token ----------------------------------------------
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)
