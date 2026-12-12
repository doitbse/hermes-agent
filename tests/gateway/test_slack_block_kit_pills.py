"""Bare same-workspace Slack URLs render as native ``message_mention`` / ``channel`` pills."""

import pytest

from plugins.platforms.slack.block_kit import (
    _flatten_inline,
    _inline_elements,
    blocks_fallback_text,
    estimate_text_chars,
    normalize_workspace_host,
    render_blocks,
    validate_slack_markdown,
)

HOST = "acme.slack.com"
PERMALINK = "https://acme.slack.com/archives/C0123ABCD/p1797056547517069"


def _section_elements(md, workspace_host=HOST):
    (block,) = render_blocks(md, workspace_host=workspace_host)
    return block["elements"][0]["elements"]


def _only(md, workspace_host=HOST):
    els = [e for e in _section_elements(md, workspace_host) if e.get("type") != "text"]
    assert len(els) == 1, els
    return els[0]


@pytest.mark.parametrize("chan", ["C0123ABCD", "D0123ABCD", "G0ABC1234"])
def test_bare_permalink_becomes_message_mention(chan):
    url = f"https://acme.slack.com/archives/{chan}/p1797056547517069"
    assert _only(f"see {url}") == {
        "type": "message_mention", "channel_id": chan, "message_ts": "1797056547.517069", "url": url}


def test_valid_thread_ts_is_kept_and_invalid_dropped():
    url = PERMALINK + "?thread_ts=1797056547.517069&cid=C0123ABCD"
    el = _only(url)
    assert el["thread_ts"] == "1797056547.517069" and el["url"] == url
    assert "thread_ts" not in _only(PERMALINK + "?thread_ts=bogus")


@pytest.mark.parametrize("md, style", [
    (f"**{PERMALINK}**", {"bold": True}),
    (f"*{PERMALINK}*", {"italic": True}),
    (f"~~{PERMALINK}~~", {"strike": True}),
    (f"**~~{PERMALINK}~~**", {"bold": True, "strike": True}),
])
def test_emphasised_permalink_keeps_supported_style(md, style):
    el = _only(md)
    assert el["type"] == "message_mention" and el["style"] == style


def test_message_mention_style_never_carries_code():
    el = _inline_elements(f"[**{PERMALINK}**]({PERMALINK})", HOST)
    assert el[0]["type"] == "message_mention" and "code" not in el[0]["style"]


@pytest.mark.parametrize("chan", ["C0123ABCD", "D0123ABCD", "G0ABC1234"])
@pytest.mark.parametrize("wrap", ["{}", "**{}**", "*{}*", "~~{}~~"])
def test_bare_archive_url_becomes_unstyled_channel(chan, wrap):
    url = f"https://acme.slack.com/archives/{chan}"
    assert _only(wrap.format(url)) == {"type": "channel", "channel_id": chan}
    assert _only(wrap.format(url + "/")) == {"type": "channel", "channel_id": chan}


def test_angle_autolink_converts_like_bare_url():
    assert _only(f"<{PERMALINK}>")["type"] == "message_mention"
    assert _only("<https://acme.slack.com/archives/D0123ABCD>") == {
        "type": "channel", "channel_id": "D0123ABCD"}


@pytest.mark.parametrize("md", [f"[permalink]({PERMALINK})", f"<{PERMALINK}|permalink>"])
def test_custom_label_stays_link(md):
    assert _only(md) == {"type": "link", "url": PERMALINK, "text": "permalink"}


@pytest.mark.parametrize("url", [
    "https://other.slack.com/archives/C0123ABCD/p1797056547517069",
    "https://other.slack.com/archives/C0123ABCD",
    "https://acme.slack.com.evil.example/archives/C0123ABCD",
    PERMALINK + "#frag",
    "https://acme.slack.com/archives/C0123ABCD?foo=1",
    "https://acme.slack.com/archives/U0123ABCD",
    "http://acme.slack.com/archives/C0123ABCD",
    "https://example.com/archives/C0123ABCD",
])
def test_other_urls_stay_link(url):
    assert _only(url) == {"type": "link", "url": url}


def test_no_workspace_host_keeps_link():
    assert _only(PERMALINK, workspace_host=None) == {"type": "link", "url": PERMALINK}
    (block,) = render_blocks(PERMALINK)
    assert block["elements"][0]["elements"] == [{"type": "link", "url": PERMALINK}]


def test_backticked_slack_url_stays_code():
    assert _section_elements(f"`{PERMALINK}`") == [
        {"type": "text", "text": PERMALINK, "style": {"code": True}}]


@pytest.mark.parametrize("raw", ["https://acme.slack.com/", " HTTPS://Acme.Slack.com ", HOST])
def test_workspace_host_normalized(raw):
    assert normalize_workspace_host(raw) == HOST
    assert _only(PERMALINK, workspace_host=raw)["type"] == "message_mention"


def test_pills_render_in_lists_quotes_and_tables():
    md = f"- {PERMALINK}\n\n> {PERMALINK}\n\n| a |\n| - |\n| {PERMALINK} |"
    blocks = render_blocks(md, workspace_host=HOST)
    types = []

    def walk(node):
        if isinstance(node, list):
            for n in node:
                walk(n)
        elif isinstance(node, dict):
            types.append(node.get("type"))
            walk(node.get("elements"))
            walk(node.get("rows"))
    walk(blocks)
    assert types.count("message_mention") == 3 and "link" not in types


@pytest.mark.parametrize("url, what", [
    (PERMALINK, "a message link"),
    ("https://acme.slack.com/archives/D0123ABCD", "a channel mention"),
])
def test_heading_with_same_workspace_slack_url_rejected(url, what):
    (violation,) = validate_slack_markdown(f"# See {url}\n\nbody", workspace_host=HOST)
    assert what in violation


def test_flatten_estimate_and_fallback_handle_message_mention():
    el = {"type": "message_mention", "channel_id": "C1", "message_ts": "1.2", "url": PERMALINK}
    assert _flatten_inline([el]) == PERMALINK
    assert estimate_text_chars(el) == len(PERMALINK) + 3
    block = {"type": "rich_text", "elements": [{"type": "rich_text_section", "elements": [el]}]}
    assert blocks_fallback_text([block]) == f"<{PERMALINK}>"


@pytest.mark.parametrize("token, chan", [("<#D0123ABCD>", "D0123ABCD"), ("<#G0ABC1234|grp>", "G0ABC1234")])
def test_channel_mention_tokens_still_emit_channel(token, chan):
    assert _only(f"ping {token}") == {"type": "channel", "channel_id": chan}
