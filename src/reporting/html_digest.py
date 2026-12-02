"""HTML digest report generator.

Design note — separation of rendering from delivery
----------------------------------------------------
This module's single responsibility is turning data models into an HTML
file on disk.  It knows nothing about how the report reaches the user.

The orchestrator (``src/main.py``) calls ``render_daily_digest``, receives
a ``Path``, and can hand it to any delivery mechanism:

* Local preview  → open the path in a browser.
* AWS SES        → ``ses.send_raw_email(Data=path.read_bytes())``.
* S3 upload      → ``s3.upload_file(str(path), bucket, key)``.

None of those delivery paths require touching this file.  The Jinja2
template lives in ``src/reporting/templates/digest.html``; a designer can
iterate on CSS and HTML structure without touching Python at all.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.models import EmailThread, ThreadIntelligence, WindowMetrics
from src.processing.thread_rules import AUTOMATED_NOISE, AWAITING_THEIR_REPLY, NEEDS_USER_REPLY

# Template directory is relative to this file's location
_TEMPLATE_DIR = Path(__file__).parent / "templates"


def render_daily_digest(
    metrics: WindowMetrics,
    items: list[tuple[EmailThread, str, ThreadIntelligence]],
    output_dir: Path,
) -> Path:
    """Render the daily email intelligence digest to an HTML file.

    Args:
        metrics: Window-level sent/received/thread counts.
        items: One tuple per thread: ``(thread, turn_state, intelligence)``.
        output_dir: Directory in which to write the HTML file.  Created
            automatically if it does not exist.

    Returns:
        Absolute path to the written HTML file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(tz=timezone.utc)
    date_str = now.strftime("%Y-%m-%d")

    # ------------------------------------------------------------------ #
    # Bucket items into the three report sections                         #
    # ------------------------------------------------------------------ #
    action_items: list[tuple[EmailThread, ThreadIntelligence]] = []
    awaiting_items: list[tuple[EmailThread, ThreadIntelligence]] = []
    noise_items: list[tuple[EmailThread, ThreadIntelligence]] = []

    for thread, turn_state, intel in items:
        if turn_state == NEEDS_USER_REPLY and intel.priority in ("High", "Medium"):
            action_items.append((thread, intel))
        elif turn_state == AWAITING_THEIR_REPLY:
            awaiting_items.append((thread, intel))
        else:
            # AUTOMATED_NOISE, Low-priority NEEDS_USER_REPLY, etc.
            noise_items.append((thread, intel))

    # Sort action items: High before Medium
    _priority_order = {"High": 0, "Medium": 1, "Low": 2}
    action_items.sort(key=lambda t: _priority_order.get(t[1].priority, 9))

    # ------------------------------------------------------------------ #
    # Render                                                               #
    # ------------------------------------------------------------------ #
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("digest.html")

    html = template.render(
        date_str=date_str,
        generated_at=now.strftime("%Y-%m-%d %H:%M UTC"),
        lookback_hours=int(
            round((metrics.window_end - metrics.window_start).total_seconds() / 3600)
        ),
        window_start=metrics.window_start.strftime("%Y-%m-%d %H:%M UTC"),
        window_end=metrics.window_end.strftime("%Y-%m-%d %H:%M UTC"),
        metrics=metrics,
        action_items=action_items,
        awaiting_items=awaiting_items,
        noise_items=noise_items,
    )

    output_path = output_dir / f"digest_{date_str}.html"
    output_path.write_text(html, encoding="utf-8")
    return output_path
