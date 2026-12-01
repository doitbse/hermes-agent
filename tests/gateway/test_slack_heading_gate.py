"""Strict Slack heading rules: ``validate_slack_markdown`` + the ``before_final`` hook that enforces
them for top-level Slack turns under ``rich_blocks``."""

from unittest.mock import MagicMock, patch

import pytest

from plugins.platforms.slack import heading_gate
from plugins.platforms.slack.block_kit import _heading_block, render_blocks, validate_slack_markdown


@pytest.mark.parametrize("heading, reason", [
    ("## Ping <#C0123ABC> now", "channel mention"),
    ("## Ping <#C0123ABC|general> now", "channel mention"),
    ("# Thanks <@U0123ABC>", "user mention"),
    ("### Team <!subteam^S0123ABC>", "user-group mention"),
    ("## <!here> deploy done", "broadcast"),
    ("## <!channel> heads up", "broadcast"),
    ("## <!everyone> heads up", "broadcast"),
    ("## See [the docs](https://example.com/docs)", "a link"),
    ("## See <https://example.com|the docs>", "a link"),
    ("## See <https://example.com>", "a link"),
    ("## Report at https://example.com/r/1", "a link"),
])
def test_heading_with_mention_or_link_is_rejected(heading, reason):
    (violation,) = validate_slack_markdown(f"intro\n\n{heading}\n\nbody")
    assert violation.startswith("Line 3 heading ") and reason in violation
    assert repr(heading.lstrip("#").strip()) in violation
    assert "move it into the body text" in violation


def test_overlong_heading_is_rejected_with_its_length():
    (violation,) = validate_slack_markdown("# " + "x" * 151)
    assert "151 characters" in violation and "150" in violation and "shorten" in violation


def test_heading_at_the_cap_and_markup_not_counted():
    assert validate_slack_markdown("# " + "x" * 150) == []
    assert validate_slack_markdown("# **" + "x" * 150 + "**") == []


def test_each_heading_and_reason_is_reported():
    out = validate_slack_markdown("# A <@U1> and [b](https://b.c)\n## fine\n### <!here>")
    assert len(out) == 3
    assert [v.split(" heading")[0] for v in out] == ["Line 1", "Line 1", "Line 3"]


@pytest.mark.parametrize("heading", [
    "### Fix Result<T, E>",
    "### Use `<a>` tags",
    "### Call `<@U123>` literally",
    "### Fetch `https://example.com` in code",
    "## :rocket: Launch :white_check_mark:",
    "## Plain **bold** _italic_ heading",
    "## a < b and c > d",
])
def test_ordinary_headings_pass(heading):
    assert validate_slack_markdown(heading) == []


def test_headings_inside_fences_are_ignored():
    md = "```\n# <@U1> [x](https://x.y)\n```\n~~~md\n## <!here>\n~~~\n  ```\n  # <#C1>\n  ```"
    assert validate_slack_markdown(md) == []


def test_unclosed_fence_swallows_the_rest_like_the_renderer():
    md = "```\n# <@U1>"
    assert validate_slack_markdown(md) == []
    assert render_blocks(md)[0]["type"] == "rich_text"


def test_mentions_and_links_outside_headings_are_fine():
    assert validate_slack_markdown("Hi <@U1>, see [docs](https://x.y) and <!here>\n- <#C1>") == []


@pytest.mark.parametrize("text", [
    "**Status: [tracker](https://x.com/t)**", "Hi <@U1>", ":rocket: <https://a.b|go>",
])
def test_heading_block_is_always_a_header(text):
    block = _heading_block(text, 2)
    assert block["type"] == "header" and block["level"] == 2
    assert block["text"]["type"] == "plain_text"


# --- before_final hook ------------------------------------------------------

_BAD = "## Deploy <@U1>\n\nAll good."


def _hook(response=_BAD, **kw):
    with patch.object(heading_gate, "rich_blocks_enabled", return_value=kw.pop("rich", True)) as rich:
        return heading_gate.before_final(response=response, **{"platform": "slack", **kw}), rich


def test_hook_bounces_bad_slack_heading():
    result, _ = _hook()
    assert result["action"] == "continue"
    assert "Line 1 heading 'Deploy <@U1>'" in result["message"]
    assert "keep everything else unchanged" in result["message"]


@pytest.mark.parametrize("kw", [
    {"rich": False}, {"is_subagent": True}, {"platform": "cli"}, {"platform": "subagent"},
    {"platform": "cron"}, {"platform": "discord"},
])
def test_hook_skips_outside_top_level_rich_slack(kw):
    assert _hook(**kw)[0] is None


def test_hook_skips_config_lookup_for_clean_reply():
    result, rich = _hook(response="## Fine\n\nHi <@U1>")
    assert result is None and not rich.called


def test_hook_fails_open_when_config_lookup_breaks():
    with patch.object(heading_gate, "rich_blocks_enabled", side_effect=RuntimeError("boom")):
        assert heading_gate.before_final(response=_BAD, platform="slack") is None


@pytest.mark.parametrize("yaml_text, expected", [
    ("platforms:\n  slack:\n    extra:\n      rich_blocks: true\n", True),
    ("platforms:\n  slack:\n    extra:\n      rich_blocks: false\n", False),
    ("", False),
])
def test_rich_blocks_resolves_from_profile_config(tmp_path, monkeypatch, yaml_text, expected):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(yaml_text, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert heading_gate.rich_blocks_enabled() is expected


def test_plugin_registers_before_final_hook():
    from plugins.platforms.slack.adapter import register

    ctx = MagicMock()
    register(ctx)
    ctx.register_hook.assert_any_call("before_final", heading_gate.before_final)
