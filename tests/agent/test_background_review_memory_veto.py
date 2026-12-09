"""``pre_memory_sync`` veto on ``background_review``: a vetoed session never builds the review fork."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent.background_review as bg
from hermes_cli import plugins


@pytest.fixture
def forks(monkeypatch):
    """Records each review fork the worker builds (the LLM call is never made)."""
    built = []
    monkeypatch.setattr(bg, "_parent_can_emit_tool_calls", lambda agent: True)
    monkeypatch.setattr(bg, "_set_thread_approval_callback", lambda cb: None)
    monkeypatch.setattr(bg, "_run_review_fork", lambda agent, *a, **k: built.append(agent.session_id))
    return built


def _veto(monkeypatch, blocked_ids):
    seen = []

    def _invoke(name, **kwargs):
        seen.append((name, kwargs))
        return [{"action": "block"}] if kwargs.get("session_id") in blocked_ids else None

    monkeypatch.setattr(plugins, "invoke_hook", _invoke)
    return seen


def _parent(session_id):
    return SimpleNamespace(session_id=session_id, memory_notifications="off", _safe_print=lambda *a, **k: None,
                           background_review_callback=None)


def test_vetoed_session_skips_fork_and_releases_the_run(monkeypatch, forks):
    seen = _veto(monkeypatch, {"off-thread"})
    agent = _parent("off-thread")
    run = bg.prepare_background_review_run(agent)
    bg._run_review_in_thread(agent, [{"role": "user", "content": "hi"}], "review", review_run=run)
    assert forks == []
    assert ("pre_memory_sync", {"event": "background_review", "session_id": "off-thread"}) in seen
    # The guard is released, so a later review (after the veto lifts) is not wedged.
    assert run.request_done.is_set()
    assert bg.prepare_background_review_run(agent) is not None


def test_allowed_session_builds_fork(monkeypatch, forks):
    _veto(monkeypatch, {"off-thread"})
    agent = _parent("normal-thread")
    bg._run_review_in_thread(agent, [{"role": "user", "content": "hi"}], "review",
                             review_run=bg.prepare_background_review_run(agent))
    assert forks == ["normal-thread"]
