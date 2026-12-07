"""``pre_memory_sync`` veto hook gating ``MemoryManager`` external persistence."""

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from hermes_cli import plugins
from hermes_cli.plugins import VALID_HOOKS


class _Provider(MemoryProvider):
    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "recording"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        return None

    def get_tool_schemas(self):
        return []

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        self.calls.append("sync_turn")

    def on_session_end(self, messages):
        self.calls.append("on_session_end")

    def on_pre_compress(self, messages):
        self.calls.append("on_pre_compress")
        return "ctx"

    def on_memory_write(self, action, target, content, metadata=None):
        self.calls.append("on_memory_write")


@pytest.fixture
def hook(monkeypatch):
    """Patch ``invoke_hook``; ``hook.result`` is what it returns, ``hook.seen`` records calls."""
    state = type("State", (), {})()
    state.result = None
    state.seen = []

    def _invoke(name, **kwargs):
        state.seen.append((name, kwargs))
        return state.result

    monkeypatch.setattr(plugins, "invoke_hook", _invoke)
    return state


@pytest.fixture
def manager():
    mgr = MemoryManager()
    provider = _Provider()
    mgr.add_provider(provider)
    mgr.provider = provider
    yield mgr
    mgr.flush_pending(timeout=5)


def _sync(mgr, session_id="s1"):
    mgr.sync_all("hello", "world", session_id=session_id)
    mgr.flush_pending(timeout=5)


def test_pre_memory_sync_is_valid_hook():
    assert "pre_memory_sync" in VALID_HOOKS


@pytest.mark.parametrize("result", [[{"action": "block"}], {"action": "block"}, [None, {"action": "block"}]])
def test_sync_all_skipped_when_blocked(manager, hook, result):
    hook.result = result
    _sync(manager)
    assert manager.provider.calls == []


@pytest.mark.parametrize("result", [None, [], [None], [{"action": "allow"}]])
def test_sync_all_runs_when_allowed(manager, hook, result):
    hook.result = result
    _sync(manager)
    assert manager.provider.calls == ["sync_turn"]


def test_on_session_end_gated(manager, hook):
    hook.result = [{"action": "block"}]
    manager.on_session_end([{"role": "user", "content": "hi"}])
    assert manager.provider.calls == []
    hook.result = None
    manager.on_session_end([{"role": "user", "content": "hi"}])
    assert manager.provider.calls == ["on_session_end"]


def test_on_pre_compress_gated(manager, hook):
    hook.result = [{"action": "block"}]
    assert manager.on_pre_compress([]) == ""
    assert manager.provider.calls == []
    hook.result = None
    assert manager.on_pre_compress([]) == "ctx"
    assert manager.provider.calls == ["on_pre_compress"]


def test_on_memory_write_gated(manager, hook):
    hook.result = [{"action": "block"}]
    manager.on_memory_write("add", "memory", "x")
    assert manager.provider.calls == []
    hook.result = None
    manager.on_memory_write("add", "memory", "x")
    assert manager.provider.calls == ["on_memory_write"]


def test_event_and_session_id_passed(manager, hook):
    _sync(manager, session_id="abc")
    manager.on_session_end([], session_id="def")
    manager.on_pre_compress([], session_id="ghi")
    manager.on_memory_write("add", "memory", "x", session_id="jkl")
    assert hook.seen == [
        ("pre_memory_sync", {"event": "sync_turn", "session_id": "abc"}),
        ("pre_memory_sync", {"event": "on_session_end", "session_id": "def"}),
        ("pre_memory_sync", {"event": "on_pre_compress", "session_id": "ghi"}),
        ("pre_memory_sync", {"event": "on_memory_write", "session_id": "jkl"}),
    ]


def test_stored_session_id_is_fallback(manager, hook):
    manager.initialize_all("init-id")
    manager.on_session_end([])
    manager.on_session_switch("next-id")
    manager.on_pre_compress([])
    assert [kw["session_id"] for _, kw in hook.seen] == ["init-id", "next-id"]


def test_hook_failure_fails_open(manager, monkeypatch):
    def _boom(name, **kwargs):
        raise RuntimeError("plugin system down")

    monkeypatch.setattr(plugins, "invoke_hook", _boom)
    _sync(manager)
    assert manager.provider.calls == ["sync_turn"]
