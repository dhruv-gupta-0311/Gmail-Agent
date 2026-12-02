"""Paginated, read-only Gmail thread fetcher."""

import time
from datetime import datetime, timezone


def fetch_active_threads(service, lookback_hours: int) -> list[dict]:
    """Return full thread histories for every thread active in the lookback window.

    Steps:
    1. Compute a Unix epoch timestamp for ``now - lookback_hours``.
    2. Query ``users.messages.list`` with an ``after:<epoch>`` filter,
       following ``nextPageToken`` until the result set is exhausted.
    3. Collect unique ``threadId`` values, preserving first-seen order.
    4. Retrieve each thread in full via ``users.threads.get`` with
       ``format="full"``.

    Args:
        service: Authenticated Gmail API resource
                 (from :func:`src.gmail.auth.get_gmail_service`).
        lookback_hours: How many hours back to search for messages.

    Returns:
        A list of raw thread ``dict`` objects as returned by the Gmail API,
        ordered by the first time their ``threadId`` appeared in the message
        listing.
    """
    # --- 1. Compute lookback epoch -----------------------------------------
    now_epoch = int(time.time())
    lookback_seconds = lookback_hours * 3600
    after_epoch = now_epoch - lookback_seconds

    # --- 2. Page through messages.list -------------------------------------
    seen_thread_ids: dict[str, None] = {}  # ordered set via dict insertion order
    messages_resource = service.users().messages()

    request = messages_resource.list(
        userId="me",
        q=f"after:{after_epoch}",
    )

    while request is not None:
        response: dict = request.execute()
        for msg in response.get("messages", []):
            thread_id: str = msg["threadId"]
            if thread_id not in seen_thread_ids:
                seen_thread_ids[thread_id] = None

        # Follow pagination
        next_page_token = response.get("nextPageToken")
        if next_page_token:
            request = messages_resource.list(
                userId="me",
                q=f"after:{after_epoch}",
                pageToken=next_page_token,
            )
        else:
            request = None

    # --- 3. Fetch full thread histories ------------------------------------
    threads_resource = service.users().threads()
    threads: list[dict] = []

    for thread_id in seen_thread_ids:
        thread = threads_resource.get(
            userId="me",
            id=thread_id,
            format="full",
        ).execute()
        threads.append(thread)

    return threads
