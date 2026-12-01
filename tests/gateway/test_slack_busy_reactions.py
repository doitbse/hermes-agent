"""Slack busy follow-ups are acknowledged with an :eyes: reaction instead of a text busy-ack, and a
finished turn clears :eyes: without stamping :white_check_mark: (failures still get :x:)."""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SessionSource, build_session_key
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from plugins.platforms.slack.adapter import SlackAdapter


# ---------------------------------------------------------------------------
# Adapter-level reaction lifecycle
# ---------------------------------------------------------------------------

def _slack(**extra):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***", extra=extra))
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._app.client.reactions_add = AsyncMock()
    adapter._app.client.reactions_remove = AsyncMock()
    return adapter


def _slack_event(ts, *, thread_ts="100.000"):
    source = SessionSource(platform=Platform.SLACK, chat_id="C123", chat_type="group",
                           user_id="U_USER", thread_id=thread_ts)
    return MessageEvent(text=f"msg {ts}", message_type=MessageType.TEXT, source=source, message_id=ts)


def _names(mock):
    return [c.kwargs["name"] for c in mock.call_args_list]


def _targets(mock):
    return [(c.kwargs["timestamp"], c.kwargs["name"]) for c in mock.call_args_list]


@pytest.mark.asyncio
async def test_busy_ack_eyes_unmentioned_thread_reply_and_every_rapid_followup():
    adapter = _slack()
    events = [_slack_event(f"200.00{i}") for i in range(3)]  # never mentioned, never tracked before
    for event in events:
        assert await adapter.on_busy_message_ack(event, mode="queue") is True
    assert _targets(adapter._app.client.reactions_add) == [(e.message_id, "eyes") for e in events]
    assert all(e.message_id in adapter._reacting_message_ids for e in events)


@pytest.mark.asyncio
async def test_busy_ack_is_idempotent_per_message():
    adapter = _slack()
    event = _slack_event("200.001")
    assert await adapter.on_busy_message_ack(event, mode="interrupt") is True
    assert await adapter.on_busy_message_ack(event, mode="queue") is True
    assert _names(adapter._app.client.reactions_add) == ["eyes"]


@pytest.mark.asyncio
async def test_busy_ack_declines_when_reactions_disabled_or_no_message_id():
    adapter = _slack(reactions="false")
    assert await adapter.on_busy_message_ack(_slack_event("200.001"), mode="queue") is False
    enabled = _slack()
    assert await enabled.on_busy_message_ack(_slack_event(None), mode="queue") is False
    adapter._app.client.reactions_add.assert_not_awaited()
    enabled._app.client.reactions_add.assert_not_awaited()


@pytest.mark.asyncio
async def test_busy_ack_falls_back_to_text_when_reaction_fails():
    adapter = _slack()
    adapter._app.client.reactions_add = AsyncMock(side_effect=RuntimeError("missing_scope"))
    assert await adapter.on_busy_message_ack(_slack_event("200.001"), mode="queue") is False


@pytest.mark.asyncio
async def test_queued_followup_drains_without_duplicate_eyes_and_clears_on_success():
    adapter = _slack()
    event = _slack_event("200.001")
    await adapter.on_busy_message_ack(event, mode="queue")
    await adapter.on_processing_start(event)  # the runner drains the queued follow-up
    assert _names(adapter._app.client.reactions_add) == ["eyes"]

    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    assert _names(adapter._app.client.reactions_add) == ["eyes"]  # no white_check_mark
    assert _targets(adapter._app.client.reactions_remove) == [("200.001", "eyes")]
    assert "200.001" not in adapter._reacting_message_ids


@pytest.mark.asyncio
async def test_steered_followup_settles_by_removing_eyes_only():
    adapter = _slack()
    event = _slack_event("200.001")
    await adapter.on_busy_message_ack(event, mode="steer")
    await adapter.on_busy_message_settled(event)
    assert _names(adapter._app.client.reactions_add) == ["eyes"]
    assert _targets(adapter._app.client.reactions_remove) == [("200.001", "eyes")]
    await adapter.on_busy_message_settled(event)  # untracked now: no second remove
    assert adapter._app.client.reactions_remove.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, final_adds", [
    (ProcessingOutcome.SUCCESS, ["eyes"]),
    (ProcessingOutcome.FAILURE, ["eyes", "x"]),
    (ProcessingOutcome.CANCELLED, ["eyes"]),
])
async def test_trigger_message_completion(outcome, final_adds):
    adapter = _slack()
    event = _slack_event("100.000")
    adapter._track_reacting_message("", "100.000")  # a mentioned trigger message
    await adapter.on_processing_start(event)
    await adapter.on_processing_complete(event, outcome)
    assert _names(adapter._app.client.reactions_add) == final_adds
    assert "white_check_mark" not in _names(adapter._app.client.reactions_add)
    assert _names(adapter._app.client.reactions_remove) == ["eyes"]


# ---------------------------------------------------------------------------
# Gateway busy path: native ack replaces the text ack, undebounced
# ---------------------------------------------------------------------------

def _make_runner(mode):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._draining = False
    runner._busy_input_mode = mode
    runner._busy_text_mode = "interrupt"
    runner.adapters = {}
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner.session_store = None
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda _source: True
    return runner


def _gateway_adapter(native_ack: bool):
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = Platform.SLACK
    adapter._text_debounce = {}
    adapter._busy_text_debounce_seconds = 0.6
    adapter.on_busy_message_ack = AsyncMock(return_value=native_ack)
    adapter.on_busy_message_settled = AsyncMock()
    return adapter


def _busy_setup(mode, native_ack, *, steer_ok=False):
    runner = _make_runner(mode)
    adapter = _gateway_adapter(native_ack)
    source = SessionSource(platform=Platform.SLACK, chat_id="C123", chat_type="group",
                           user_id="U_USER", thread_id="100.000")
    sk = build_session_key(source)
    agent = MagicMock()
    agent.get_activity_summary.return_value = {"seconds_since_activity": 0.0}
    agent.steer.return_value = steer_ok
    runner._running_agents[sk] = agent
    runner._session_state(sk).turn.agent = agent
    runner._session_state(sk).turn.started_ts = time.time() - 600
    runner.adapters[Platform.SLACK] = adapter
    events = [MessageEvent(text=f"follow-up {i}", message_type=MessageType.TEXT, source=source,
                           message_id=f"200.00{i}") for i in range(3)]
    return runner, adapter, sk, events


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["interrupt", "queue", "steer"])
async def test_rapid_busy_followups_get_native_ack_and_no_text(mode):
    runner, adapter, sk, events = _busy_setup(mode, native_ack=True, steer_ok=(mode == "steer"))
    for event in events:
        assert await runner._handle_active_session_busy_message(event, sk) is True
    assert [c.args[0] for c in adapter.on_busy_message_ack.await_args_list] == events
    assert all(c.kwargs["mode"] == mode for c in adapter.on_busy_message_ack.await_args_list)
    adapter._send_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_text_ack_still_sent_when_adapter_declines_native_ack():
    runner, adapter, sk, events = _busy_setup("interrupt", native_ack=False)
    await runner._handle_active_session_busy_message(events[0], sk)
    adapter.on_busy_message_ack.assert_awaited_once()
    adapter._send_with_retry.assert_awaited_once()


@pytest.mark.asyncio
async def test_busy_ack_disabled_env_skips_native_ack_too(monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    runner, adapter, sk, events = _busy_setup("queue", native_ack=True)
    await runner._handle_active_session_busy_message(events[0], sk)
    adapter.on_busy_message_ack.assert_not_awaited()
    adapter._send_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_steered_followups_settle_when_turn_ends():
    runner, adapter, sk, events = _busy_setup("steer", native_ack=True, steer_ok=True)
    runner._intake_adapter_for = lambda _source: adapter
    opener = MessageEvent(text="opener", message_type=MessageType.TEXT, source=events[0].source,
                          message_id="100.000")
    runner._session_state(sk).turn.event = opener
    for event in events[:2]:
        await runner._handle_active_session_busy_message(event, sk)
    assert runner._session_state(sk).turn.steered_events == events[:2]

    steered = runner._take_steered_events(sk, None)
    await runner._settle_steered_events(steered)
    assert [c.args[0] for c in adapter.on_busy_message_settled.await_args_list] == events[:2]
    assert runner._session_state(sk).turn.steered_events == []


@pytest.mark.asyncio
async def test_setup_guard_followup_gets_native_ack_without_notice(monkeypatch):
    from gateway.run import _AGENT_PENDING_SENTINEL
    from gateway.run_turn_setup_guard import pending_setup_busy_ack

    monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "1")
    runner, adapter, sk, events = _busy_setup("queue", native_ack=True)
    runner._session_state(sk).turn.agent = _AGENT_PENDING_SENTINEL  # stalled in setup: would notify
    assert await pending_setup_busy_ack(runner, sk, events[0]) is None
    adapter.on_busy_message_ack.assert_awaited_once()
    assert adapter.on_busy_message_ack.await_args.kwargs["mode"] == "setup"

    adapter.on_busy_message_ack.return_value = False
    assert await pending_setup_busy_ack(runner, sk, events[1])  # falls back to the text notice
