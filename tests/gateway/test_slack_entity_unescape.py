"""Slack HTML entities reach the agent decoded exactly once.

Slack escapes ``&``/``<``/``>`` in flat ``text``, legacy attachment fields and Block Kit text objects
(``section``/``header``/``context``), but delivers ``rich_text`` elements and ``table`` cells raw. So
the first group is decoded in a single pass (``&amp;lt;`` is a literal ``&lt;``), and the second is
left alone: an entity found there was typed by the author.
"""

import json

import pytest

from plugins.platforms.slack.adapter import (
    SlackAdapter,
    _extract_additional_text_from_slack_blocks,
    _extract_text_from_slack_attachments,
    _extract_text_from_slack_blocks,
    _serialize_slack_blocks_for_agent,
)
from plugins.platforms.slack.adapter_forwarded import append_forwards, forward_body

ESCAPED = "R&amp;D &lt;b&gt; &amp;lt;"
DECODED = "R&D <b> &lt;"


def _mrkdwn(text):
    return {"type": "mrkdwn", "text": text}


def _plain(text):
    return {"type": "plain_text", "text": text}


def _rich(text, kind="rich_text_section"):
    return {"type": "rich_text", "elements": [{"type": kind, "elements": [{"type": "text", "text": text}]}]}


def _table(text):
    return {"type": "table", "rows": [[{"type": "raw_text", "text": text}, {"type": "raw_text", "text": "cell"}]]}


def _forward(blocks=None, **fields):
    att = {"is_share": True, "is_msg_unfurl": True, "author_name": "Scout", **fields}
    if blocks is not None:
        att["message_blocks"] = [{"message": {"blocks": blocks}}]
    return att


# -- forwarded messages ----------------------------------------------------------------------


def test_forwarded_app_blocks_are_decoded_once():
    body = forward_body(_forward([
        {"type": "header", "level": 3, "text": _plain(f"head {ESCAPED}")},
        {"type": "section", "text": _mrkdwn(f"text {ESCAPED}"),
         "fields": [_mrkdwn(f"field1 {ESCAPED}"), _mrkdwn(f"field2 {ESCAPED}")]},
        {"type": "context", "elements": [
            {"type": "image", "image_url": "https://example.com/i.png", "alt_text": "icon"},
            _mrkdwn(f"context {ESCAPED}")]},
    ]), _extract_text_from_slack_blocks)
    assert body.splitlines() == [
        f"{name} {DECODED}" for name in ("head", "text", "field1", "field2", "context")]


def test_forwarded_rich_text_and_table_keep_typed_entities():
    body = forward_body(_forward([_rich(ESCAPED), _table(ESCAPED)]), _extract_text_from_slack_blocks)
    assert body.splitlines() == [ESCAPED, f"{ESCAPED} | cell"]


@pytest.mark.parametrize("fields", [
    {"text": ESCAPED, "fallback": "unused"},
    {"text": "", "fallback": ESCAPED},
    {"fallback": ESCAPED},
])
def test_forward_text_and_fallback_are_decoded_once(fields):
    assert forward_body(_forward(**fields), _extract_text_from_slack_blocks) == DECODED


@pytest.mark.parametrize("seen, forward", [
    # Flat event text is escaped, the forward's body is decoded.
    ("fyi: the R&amp;D deploy failed twice on staging",
     _forward(text="the R&amp;D deploy failed twice on staging")),
    # A raw rich_text quote already appended to the message, holding an entity its author typed.
    ("fyi\n> the R&amp;D deploy failed twice on staging",
     _forward([_rich("the R&amp;D deploy failed twice on staging")])),
])
def test_quoted_forward_with_entities_is_not_repeated(seen, forward):
    out = append_forwards(seen, [forward], _extract_text_from_slack_blocks)
    assert out.count("deploy failed twice") == 1
    assert "content quoted in the message above" in out


# -- block rendering and dedupe --------------------------------------------------------------


def test_header_is_decoded_while_rich_text_and_table_stay_raw():
    out = _extract_text_from_slack_blocks([
        {"type": "header", "level": 3, "text": _plain(ESCAPED)}, _rich(ESCAPED), _table(ESCAPED)])
    assert out.splitlines() == [f"### {DECODED}", ESCAPED, f"{ESCAPED} | cell"]


@pytest.mark.parametrize("flat, rich", [
    ("x &amp;amp; y", "x &amp; y"),
    ("x &amp;lt;b&amp;gt; y", "x &lt;b&gt; y"),
    ("x &amp; y", "x & y"),
])
def test_typed_entities_do_not_duplicate_the_message(flat, rich):
    assert _extract_additional_text_from_slack_blocks([_rich(rich)], flat) == ""
    assert SlackAdapter._render_message_text({"text": flat, "blocks": [_rich(rich)]}) == flat


def test_typed_entities_in_a_code_block_do_not_duplicate_the_message():
    assert _extract_additional_text_from_slack_blocks(
        [_rich("a &amp; b", "rich_text_preformatted")], "```a &amp;amp; b```") == ""


def test_new_rich_text_is_appended_with_typed_entities_intact():
    assert _extract_additional_text_from_slack_blocks(
        [_rich("quoted &amp; here", "rich_text_quote")], "look") == "> quoted &amp; here"


def test_serialized_text_objects_are_decoded_once():
    dumped = _serialize_slack_blocks_for_agent([
        {"type": "section", "text": _mrkdwn(ESCAPED), "fields": [_plain(ESCAPED)]},
        {"type": "actions", "elements": [{"type": "button", "action_id": "a&amp;b", "text": _plain(ESCAPED)}]},
    ])
    section, actions = json.loads(dumped[dumped.index("\n[") + 1:dumped.rindex("]") + 1])
    assert section["text"]["text"] == section["fields"][0]["text"] == DECODED
    button = actions["elements"][0]
    assert button["text"]["text"] == DECODED
    assert button["action_id"] == "a&amp;b"  # an identifier, not display text


# -- legacy attachments and unfurls ----------------------------------------------------------


def test_attachment_fields_are_decoded_once():
    out = _extract_text_from_slack_attachments([{
        "pretext": f"pre {ESCAPED}", "title": f"title {ESCAPED}", "text": f"text {ESCAPED}",
        "fields": [{"title": f"name {ESCAPED}", "value": f"value {ESCAPED}"}], "fallback": "unused"}])
    assert out.splitlines() == [f"{key} {DECODED}" for key in ("pre", "title", "text", "name", "value")]
    assert _extract_text_from_slack_attachments([{"fallback": ESCAPED}]) == DECODED


def test_unfurl_is_decoded_once_and_keeps_its_url():
    url = "https://example.com/?a=1&amp;b=2"
    out = SlackAdapter._append_link_unfurls("intro", [
        {"title": ESCAPED, "title_link": url, "text": f"body {ESCAPED}", "footer": f"foot {ESCAPED}"}])
    assert out == f"intro\n\n📎 [{DECODED}]({url})\n   body {DECODED}\n   _foot {DECODED}_"
    assert SlackAdapter._append_link_unfurls("intro", [{"fallback": ESCAPED}]) == f"intro\n\n📎 {DECODED}"


def test_decoded_unfurl_cannot_carry_a_live_context_reference():
    """Decoding runs before ``@`` references are made inert, so it cannot revive one."""
    from agent.context_references import parse_context_references

    out = SlackAdapter._append_link_unfurls("intro", [{"title": "t", "text": "&lt;@file:notes.txt&gt; &amp; @diff"}])
    assert "notes.txt" in out
    assert parse_context_references(out) == []


# -- thread history --------------------------------------------------------------------------


def test_history_renders_every_text_object_decoded_once():
    rendered = SlackAdapter._render_message_text({"text": "", "blocks": [
        {"type": "header", "text": _plain(f"head {ESCAPED}")},
        {"type": "section", "text": _mrkdwn(f"text {ESCAPED}")},
        {"type": "section", "fields": [_mrkdwn(f"field1 {ESCAPED}"), _mrkdwn(f"field2 {ESCAPED}")]},
        {"type": "context", "elements": [_mrkdwn(f"context {ESCAPED}")]},
    ]})
    assert rendered.splitlines() == [
        f"{name} {DECODED}" for name in ("head", "text", "field1", "field2", "context")]


@pytest.mark.parametrize("extra", [
    {"blocks": [{"type": "header", "text": _plain("A &amp; B")}]},
    {"blocks": [{"type": "section", "text": _mrkdwn("A &amp; B")}]},
    {"blocks": [{"type": "section", "fields": [_mrkdwn("A &amp; B")]}]},
    {"blocks": [{"type": "context", "elements": [_mrkdwn("A &amp; B")]}]},
    {"attachments": [{"text": "A &amp; B"}]},
], ids=["header", "section-text", "section-fields", "context", "attachment"])
def test_history_does_not_repeat_content_already_in_flat_text(extra):
    assert SlackAdapter._render_message_text({"text": "A &amp; B", **extra}) == "A &amp; B"


def test_history_keeps_a_typed_mention_escaped():
    """``&lt;@U…&gt;`` is text, ``<@U…>`` a mention: decoding flat text would erase the difference."""
    rendered = SlackAdapter._render_message_text({"text": "<@U_BOT> type &lt;@U_BOT&gt;"}, bot_uid="U_BOT")
    assert rendered == "type &lt;@U_BOT&gt;"
