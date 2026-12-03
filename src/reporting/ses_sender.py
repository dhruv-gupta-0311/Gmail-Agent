"""Amazon SES email delivery for the daily digest.

Design note
-----------
``send_digest_email`` uses the ``sesv2`` ``send_email`` API, which is the
recommended interface for SES v2.  The alternative is the older ``ses``
client's ``send_email``, which is equivalent but uses a slightly different
parameter structure.  Both work; this module uses ``sesv2`` for consistency
with the latest AWS SDK patterns.

The function requires both an HTML body and a plain-text fallback.  Email
clients that do not render HTML (or have HTML disabled for security) fall
back to the text version automatically.  SES requires at least one body type;
providing both maximises compatibility.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def send_digest_email(
    ses_client,
    sender: str,
    recipient: str,
    subject: str,
    html_body: str,
    text_fallback: str,
) -> str:
    """Send the daily digest email via Amazon SES.

    Args:
        ses_client: A ``boto3`` SES v2 client
            (``boto3.client("sesv2", region_name=...)``)
        sender: Verified sender email address (e.g. ``"noreply@example.com"``).
        recipient: Destination email address.
        subject: Email subject line.
        html_body: HTML email body (the rendered digest report).
        text_fallback: Plain-text version of the email body for clients that
            do not render HTML.

    Returns:
        The SES ``MessageId`` string from the API response.

    Raises:
        botocore.exceptions.ClientError: When the SES API call fails (e.g.
            sender not verified, recipient on suppression list, rate limit
            exceeded).
    """
    response = ses_client.send_email(
        FromEmailAddress=sender,
        Destination={"ToAddresses": [recipient]},
        Content={
            "Simple": {
                "Subject": {"Data": subject, "Charset": "UTF-8"},
                "Body": {
                    "Html": {"Data": html_body, "Charset": "UTF-8"},
                    "Text": {"Data": text_fallback, "Charset": "UTF-8"},
                },
            }
        },
    )
    message_id: str = response["MessageId"]
    logger.info("SES email sent: MessageId=%s", message_id)
    return message_id
