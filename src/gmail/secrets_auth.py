"""AWS Secrets Manager OAuth provider for serverless Gmail authentication.

Design note – token refresh write-back
---------------------------------------
Lambda containers are ephemeral.  When ``creds.refresh(Request())`` runs,
the Google OAuth library rotates the ``access_token`` in memory (and sometimes
the ``refresh_token``).  If that updated credential is **not** written back
to Secrets Manager immediately, the next Lambda invocation will start with a
stale token that may already be expired.

Short-lived access tokens expire within one hour.  Without the write-back:
* Daily schedule invocation at 08:00 → succeeds, token refreshed in memory.
* Manual retry at 08:30 → fails, starts with the stale token from Secrets.

``secrets_client.put_secret_value()`` replaces the secret's current version
string in-place, creating a new version.  This is correct — not
``create_secret``, which would fail if the secret already exists.

Secret structure
----------------
The Secrets Manager secret stores a JSON object with two keys:

.. code-block:: json

    {
      "credentials_json": "<contents of credentials.json>",
      "token_json": "<contents of token.json>"
    }

``credentials_json`` is the OAuth client configuration downloaded from the
Google Cloud Console.  ``token_json`` is the runtime-updated token that
includes ``access_token``, ``refresh_token``, ``token_uri``, ``client_id``,
``client_secret``, and ``scopes``.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import boto3
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

_SCOPES: list[str] = ["https://www.googleapis.com/auth/gmail.readonly"]


def get_gmail_service_from_secrets(secret_name: str, region_name: str):
    """Return an authenticated Gmail API service using credentials from Secrets Manager.

    Flow:
    1. Fetch the secret value from Secrets Manager (contains both
       ``credentials_json`` and ``token_json``).
    2. Load the OAuth credentials from ``token_json``.
    3. If expired and a ``refresh_token`` exists, refresh the access token
       via ``google.auth.transport.requests.Request()``.
    4. Write the refreshed ``token_json`` back to Secrets Manager so
       subsequent Lambda invocations start with a valid token.
    5. Return the authenticated ``googleapiclient.discovery.Resource``.

    Args:
        secret_name: Name of the AWS Secrets Manager secret.
        region_name: AWS region in which the secret is stored.

    Returns:
        A ``googleapiclient.discovery.Resource`` for the Gmail v1 API.

    Raises:
        ValueError: If the secret is missing ``credentials_json`` or
            ``token_json``, or if the OAuth flow cannot complete (e.g. no
            refresh token available and manual auth not possible in Lambda).
    """
    # ------------------------------------------------------------------ #
    # 1. Fetch secret                                                      #
    # ------------------------------------------------------------------ #
    secrets_client = boto3.client("secretsmanager", region_name=region_name)
    resp = secrets_client.get_secret_value(SecretId=secret_name)
    secret_dict = json.loads(resp["SecretString"])

    credentials_json_str = secret_dict.get("credentials_json")
    token_json_str = secret_dict.get("token_json")

    if not credentials_json_str:
        raise ValueError(f"Secret {secret_name!r} missing 'credentials_json' key")
    if not token_json_str:
        raise ValueError(f"Secret {secret_name!r} missing 'token_json' key")

    # ------------------------------------------------------------------ #
    # 2. Load credentials                                                  #
    # ------------------------------------------------------------------ #
    # Credentials.from_authorized_user_info expects a dict, not a JSON string
    token_dict = json.loads(token_json_str)
    creds = Credentials.from_authorized_user_info(token_dict, _SCOPES)

    # ------------------------------------------------------------------ #
    # 3. Refresh if expired                                                #
    # ------------------------------------------------------------------ #
    token_refreshed = False
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            logger.info("OAuth token expired; refreshing via Google")
            creds.refresh(Request())
            token_refreshed = True
        else:
            # No refresh token; manual browser flow required (not possible in Lambda)
            raise ValueError(
                "OAuth token invalid and no refresh_token available. "
                "Manual re-authorisation required via local CLI."
            )

    # ------------------------------------------------------------------ #
    # 4. Write updated token back to Secrets Manager                       #
    # ------------------------------------------------------------------ #
    if token_refreshed:
        updated_token_json_str = creds.to_json()
        secret_dict["token_json"] = updated_token_json_str
        secrets_client.put_secret_value(
            SecretId=secret_name,
            SecretString=json.dumps(secret_dict),
        )
        logger.info("Updated token_json written back to Secrets Manager")

    # ------------------------------------------------------------------ #
    # 5. Build Gmail service                                               #
    # ------------------------------------------------------------------ #
    return build("gmail", "v1", credentials=creds)
