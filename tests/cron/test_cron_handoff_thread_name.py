"""A continuable cron thread is named by the bare job name; any preamble is the adapter's to add.
Drives ``_open_continuable_cron_thread`` against a real running event loop."""

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from cron.scheduler_delivery import _open_continuable_cron_thread
from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture
def running_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


class _RecordingAdapter:
    name = "fake"

    def __init__(self):
        self.calls = []

    async def create_handoff_thread(self, parent_chat_id, name):
        self.calls.append((parent_chat_id, name))
        return "T1"


def test_thread_name_is_the_bare_job_name(running_loop):
    adapter = _RecordingAdapter()
    job = {"id": "weekly", "name": "Weekly review"}
    assert _open_continuable_cron_thread(job, adapter, "C1", running_loop) == "T1"
    assert adapter.calls == [("C1", "Weekly review")]


def test_thread_name_falls_back_to_job_id(running_loop):
    adapter = _RecordingAdapter()
    _open_continuable_cron_thread({"id": "weekly"}, adapter, "C1", running_loop)
    assert adapter.calls == [("C1", "weekly")]


def test_slack_thread_root_for_a_cron_has_no_preamble(running_loop, monkeypatch):
    monkeypatch.delenv("SLACK_HANDOFF_SEED_TEMPLATE", raising=False)
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***", extra={}))
    adapter._app = MagicMock()
    client = MagicMock()
    client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "1700000000.000100"})
    adapter._get_client = lambda *_a, **_kw: client
    job = {"id": "weekly", "name": "Weekly review"}
    assert _open_continuable_cron_thread(job, adapter, "C1", running_loop) == "1700000000.000100"
    client.chat_postMessage.assert_awaited_once_with(channel="C1", text="*Weekly review*")
