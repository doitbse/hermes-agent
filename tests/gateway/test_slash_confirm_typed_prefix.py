"""A typed slash-confirm reply honours the adapter's ``typed_command_prefix``.

Text prompts tell the user to answer with ``<prefix>always`` / ``<prefix>cancel``; confirm keywords
are not gateway commands, so adapters leave the prefix on and the runner must strip it — for the
default ``!``, a multi-char ``!!`` and a non-bang prefix alike.
"""

import asyncio

import pytest

from tests.gateway.test_plaintext_approval_routing import _make_runner, _make_event


@pytest.fixture(autouse=True)
def _clean_state():
    from approval import slash_confirm

    slash_confirm._pending.clear()
    yield
    slash_confirm._pending.clear()


def _reply(prefix, text):
    from approval import slash_confirm

    runner, adapter = _make_runner()
    adapter.typed_command_prefix = prefix
    event = _make_event(text)
    key = runner._session_key_for_source(event.source)
    ran = []

    async def handler(choice):
        ran.append(choice)
        return "done"

    slash_confirm.register(key, "1", "reset", handler)
    asyncio.run(runner._hm_slash_confirm_reply(event, key))
    return ran


@pytest.mark.parametrize("prefix,text,choice", [
    ("!", "!always", "always"), ("!", "!cancel", "cancel"), ("/", "/always", "always"),
    ("!!", "!!always", "always"), ("!!", "!!cancel", "cancel"), ("!!", "!always", "always"),
    (">>", ">>always", "always"), (">>", ">>cancel", "cancel"), (">>", "always", "always"),
])
def test_prefixed_confirm_reply_resolves(prefix, text, choice):
    assert _reply(prefix, text) == [choice]


def test_unrelated_prefixed_text_does_not_resolve():
    assert _reply(">>", ">>whatever") == []
