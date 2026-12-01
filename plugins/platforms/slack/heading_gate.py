"""``before_final`` hook: send a top-level Slack reply back when a heading cannot render as a
Block Kit ``header`` (plain_text, 150 chars) under ``rich_blocks``."""

from __future__ import annotations

import logging
from typing import Any, Optional

from .block_kit import validate_slack_markdown

logger = logging.getLogger(__name__)


def rich_blocks_enabled() -> bool:
    """``platforms.slack.extra.rich_blocks`` resolved like ``SlackAdapter._extra_flag`` (same
    ``PlatformConfig.extra``), in the calling turn's profile."""
    from gateway.config import Platform, load_gateway_config

    pconfig = load_gateway_config().platforms.get(Platform.SLACK)
    raw = (pconfig.extra if pconfig else {}).get("rich_blocks")
    return raw is not None and str(raw).strip().lower() in {"1", "true", "yes", "on"}


def before_final(*, response: str = "", platform: str = "", is_subagent: bool = False,
                 **_: Any) -> Optional[dict[str, str]]:
    if platform != "slack" or is_subagent:
        return None
    # Validate first: the pure scan is cheap, the config load only runs for a real violation.
    violations = validate_slack_markdown(response)
    if not violations:
        return None
    try:
        if not rich_blocks_enabled():
            return None
    except Exception:
        logger.debug("slack rich_blocks lookup failed; skipping heading gate", exc_info=True)
        return None
    listed = "\n".join(f"- {v}" for v in violations)
    return {"action": "continue", "message": (
        "[System note: your reply was NOT sent. Slack renders markdown headings as plain-text header "
        "blocks, so these headings would break:\n" + listed + "\n"
        "Resend the whole reply with only those headings fixed; keep everything else unchanged.]"
    )}
