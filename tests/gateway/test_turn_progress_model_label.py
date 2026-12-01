"""The turn's primary model and reasoning effort reach the Slack thinking task card."""

import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from gateway.run_turn_progress import format_model_label, turn_model_label
from gateway.run_turn_runner import TurnRunner
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.mark.parametrize("model,effort,label", [
    ("google/gemini-4-neon", "medium", "gemini-4-neon @ medium"),
    ("anthropic/claude-opus-5-5", None, "claude-opus-5-5"),
    ("claude-opus-5-5", "high", "claude-opus-5-5 @ high"),
    ("gemini-4-neon", "LOW", "gemini-4-neon @ low"),
    ("gemini-4-neon", "none", "gemini-4-neon"),
    ("gemini-4-neon", "off", "gemini-4-neon"),
    ("gemini-4-neon", "", "gemini-4-neon"),
    ("", "high", ""),
    (None, None, ""),
])
def test_format_model_label(model, effort, label):
    assert format_model_label(model, effort) == label


@pytest.mark.parametrize("agent,label", [
    (SimpleNamespace(model="google/gemini-4-neon", reasoning_config={"enabled": True, "effort": "medium"}),
     "gemini-4-neon @ medium"),
    (SimpleNamespace(model="google/gemini-4-neon", reasoning_config={"enabled": False, "effort": "high"}),
     "gemini-4-neon"),
    (SimpleNamespace(model="anthropic/claude-opus-5-5", reasoning_config=None), "claude-opus-5-5"),
    (SimpleNamespace(model="claude-opus-5-5", reasoning_config=None, reasoning_effort="low"), "claude-opus-5-5 @ low"),
    (SimpleNamespace(model="", reasoning_config={"effort": "high"}), ""),
    (None, ""),
])
def test_turn_model_label_reads_running_agent(agent, label):
    assert turn_model_label(agent) == label


async def _run_card(agent):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake", extra={"thinking_task_cards": True}))
    adapter._app = Mock()
    client = SimpleNamespace(
        api_call=AsyncMock(return_value={"ts": "stream-1"}),
        chat_postMessage=AsyncMock(return_value={"ts": "200.1"}),
        chat_update=AsyncMock(return_value={"ok": True}),
    )
    adapter._get_client = Mock(return_value=client)
    events = queue.Queue()
    events.put({"type": "tool.started", "tool_call_id": "call-1", "tool_name": "terminal"})
    ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="C1"), _progress_reply_to=None,
        _progress_metadata={"thread_ts": "100.1", "slack_team_id": "T1"}, _cleanup_progress=False,
        progress_queue=events, tool_progress_enabled=False,
        _run_still_current=lambda: not events.empty(), agent_holder=[agent],
    )
    await TurnRunner(None, ctx)._send_native_task_card_progress(adapter)
    return client, ctx


@pytest.mark.asyncio
async def test_turn_agent_model_and_effort_flow_into_task_card():
    # TokenDi-style session: model_override routed to vertex, reasoning effort on the session.
    agent = SimpleNamespace(model="google/gemini-4-neon", reasoning_config={"enabled": True, "effort": "medium"})
    client, ctx = await _run_card(agent)
    footer = client.chat_postMessage.await_args.kwargs["blocks"][-1]["elements"][0]["text"]
    assert "· gemini-4-neon @ medium*" in footer
    (plan,) = client.chat_update.await_args.kwargs["blocks"]
    assert plan["title"].startswith("Thought for ") and plan["title"].endswith("· gemini-4-neon @ medium")
    assert "model_label" not in ctx._progress_metadata  # the shared progress metadata is not mutated


@pytest.mark.asyncio
async def test_no_agent_model_keeps_legacy_card_text():
    client, _ctx = await _run_card(None)
    footer = client.chat_postMessage.await_args.kwargs["blocks"][-1]["elements"][0]["text"]
    assert footer.startswith("⏳ *1 step · ") and footer.split("*")[1].count(" · ") == 1
    (plan,) = client.chat_update.await_args.kwargs["blocks"]
    assert plan["title"].endswith("· 1 step")
