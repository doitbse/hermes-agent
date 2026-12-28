"""Stepped first-chunk deadline and typed watchdog stalls, from the deadline to the provider failover."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

import run_agent
from agent import chat_completion_helpers as helpers
from agent.error_classifier import FailoverReason, classify_api_error
from agent.stream_stall import StreamStallTimeout

_ENV = "HERMES_STREAM_FIRST_CHUNK_TIMEOUT"
_THOUGHTS = {"extra_body": {"thinking_config": {"includeThoughts": True}}}
_BROKEN_PIPE = "Gemini streaming request failed: [Errno 32] Broken pipe"


class GeminiAPIError(Exception):
    """Shape of a provider plugin's own error type: a plain Exception with ``status_code=None``."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _wrapped(message, cause, status_code=None):
    err = GeminiAPIError(message, status_code)
    err.__cause__ = cause
    return err


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (_ENV, "HERMES_STREAM_STALE_TIMEOUT", "HERMES_STREAM_READ_TIMEOUT", "HERMES_STREAM_RETRIES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(helpers, "_wait_stream_retry_backoff", lambda *a, **k: None)


def _agent(**kwargs):
    return run_agent.AIAgent(**{
        "api_key": "test-key", "base_url": "https://llm.example.invalid/v1", "provider": "custom",
        "model": "primary-model", "quiet_mode": True, "skip_context_files": True, "skip_memory": True,
        "enabled_toolsets": [], **kwargs})


def _call(agent, extra=None):
    kwargs = {"model": agent.model, "messages": [{"role": "user", "content": "hi"}], **(extra or {})}
    return helpers._StreamingCall(agent, kwargs, None)


def _resolved(agent, extra=None):
    call = _call(agent, extra)
    call._resolve_stale_timeout()
    call._resolve_first_chunk_timeout()
    return call._first_chunk_stale_timeout, call._stream_stale_timeout


# ── deadline resolution ─────────────────────────────────────────────────


@pytest.mark.parametrize("raw, expected", [
    ("180,240", [180.0, 240.0, 240.0]),
    (" 180 , 240 ", [180.0, 240.0, 240.0]),
    ("180", [180.0, 180.0, 180.0]),
    ("180,", [90.0] * 3), ("", [90.0] * 3), ("180,abc", [90.0] * 3), ("180,-1", [90.0] * 3), ("nan", [90.0] * 3),
])
def test_step_follows_first_chunk_stall_count(monkeypatch, raw, expected):
    monkeypatch.setenv(_ENV, raw)
    agent = _agent()
    got = []
    for agent._first_chunk_timeouts in range(3):
        got.append(_resolved(agent)[0])
    assert got == expected


def test_unset_keeps_gemini_thought_stream_default():
    assert _resolved(_agent(), _THOUGHTS) == (90.0, 180.0)


def test_implicit_stale_timeout_is_raised_and_reaches_the_socket(monkeypatch):
    monkeypatch.setenv(_ENV, "180,240")
    agent = _agent()
    assert _resolved(agent) == (180.0, 180.0)
    agent._first_chunk_timeouts = 1
    call = _call(agent)
    call._resolve_stale_timeout()
    call._resolve_first_chunk_timeout()
    assert (call._first_chunk_stale_timeout, call._stream_stale_timeout) == (240.0, 240.0)
    # Strictly later: an equal socket deadline could beat the watchdog and hide the stall from the step count.
    assert call._stream_timeouts()[1] > 240.0


@pytest.mark.parametrize("source", ["env", "config"])
def test_explicit_stale_timeout_caps_the_step(monkeypatch, source):
    monkeypatch.setenv(_ENV, "180,240")
    if source == "env":
        monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", "200")
    else:
        monkeypatch.setattr(helpers, "get_provider_stale_timeout", lambda *a: 200.0)
    agent = _agent()
    agent._first_chunk_timeouts = 1
    assert _resolved(agent) == (200.0, 200.0)


def test_step_does_not_outlive_the_run_budget(monkeypatch):
    monkeypatch.setenv(_ENV, "180,240")
    agent = _agent()
    monkeypatch.setattr(helpers, "cap_to_run_budget", lambda _agent, timeout: min(timeout, 60.0))
    assert _resolved(agent) == (60.0, 60.0)


# ── watchdog kills become typed stalls ──────────────────────────────────


def _failing_call(monkeypatch, errors, *, kill_threshold=None, first_chunk_at=None):
    """A call whose every wire attempt raises the next error, after a watchdog kill when asked."""
    call = _call(_agent())
    call._stream_stale_timeout = 600.0
    attempts = []

    def _wire(attempt_id):
        attempts.append(attempt_id)
        call._new_diag()["first_chunk_at"] = first_chunk_at
        if kill_threshold is not None:
            call._kill_stale_stream(kill_threshold + 0.3, threshold=kill_threshold)
        raise errors[min(len(attempts), len(errors)) - 1]

    monkeypatch.setattr(call, "_call_wire", _wire)
    call._call()
    return call, attempts


@pytest.mark.parametrize("raw", [
    _wrapped(_BROKEN_PIPE, httpx.ReadError("[Errno 32] Broken pipe")),
    httpx.ReadError("[Errno 32] Broken pipe"), OSError(32, "Broken pipe"),
])
def test_first_chunk_kill_is_typed_and_skips_inner_retries(monkeypatch, caplog, raw):
    with caplog.at_level("WARNING"):
        call, attempts = _failing_call(monkeypatch, [raw], kill_threshold=180.0)
    error = call.result["error"]
    assert isinstance(error, StreamStallTimeout) and error.phase == "first_chunk"
    assert (str(error), error.__cause__, len(attempts)) == ("no first chunk within 180s", raw, 1)
    assert classify_api_error(error).reason is FailoverReason.timeout
    assert not any(r.exc_info for r in caplog.records) and "Broken pipe" not in caplog.text


def test_mid_stream_kill_is_typed_and_keeps_inner_retries(monkeypatch):
    call, attempts = _failing_call(
        monkeypatch, [_wrapped(_BROKEN_PIPE, httpx.ReadError("x"))], kill_threshold=300.0, first_chunk_at=1.0)
    assert str(call.result["error"]) == "stream stalled for 300s"
    assert len(attempts) == 3


def test_http_status_racing_the_kill_is_kept(monkeypatch):
    raw = _wrapped("quota", None, status_code=429)
    call, _ = _failing_call(monkeypatch, [raw], kill_threshold=180.0)
    assert call.result["error"] is raw


# ── cause-aware transport classification ────────────────────────────────


@pytest.mark.parametrize("cause", [
    httpx.ReadError("x"), httpx.ReadTimeout("x"), TimeoutError("x"), ConnectionResetError("x"),
    _wrapped("inner", httpx.ConnectError("x")),
])
def test_wrapped_transport_error_is_a_timeout_and_retries_inside_the_stream(monkeypatch, cause):
    error = _wrapped("provider request failed", cause)
    assert classify_api_error(error).reason is FailoverReason.timeout
    call, attempts = _failing_call(monkeypatch, [error])
    assert call.result["error"] is error and len(attempts) == 3


@pytest.mark.parametrize("error", [
    _wrapped("provider request failed", ValueError("bad payload")),
    _wrapped("provider request failed", httpx.ReadError("x"), status_code=418),
])
def test_other_wrapped_errors_are_not_transport(monkeypatch, error):
    assert classify_api_error(error).reason is not FailoverReason.timeout
    assert len(_failing_call(monkeypatch, [error])[1]) == 1


# ── whole turn: real watchdog, real retry loop, real fallback walk ──────


class _HungWire:
    """Primary requests stay silent until the watchdog aborts them; other models answer at once."""

    def __init__(self, agent, monkeypatch, script=()):
        self.agent, self.models, self.deadlines, self.script = agent, [], [], list(script)
        self.aborted = threading.Event()
        monkeypatch.setattr(agent, "_create_request_openai_client", self._client)
        monkeypatch.setattr(agent, "_abort_request_openai_client", lambda *a, **k: self.aborted.set())
        monkeypatch.setattr(agent, "_close_request_openai_client", lambda *a, **k: None)
        resolve = helpers._StreamingCall._resolve_first_chunk_timeout

        def _spy(call):
            resolve(call)
            if agent.model == "primary-model":
                self.deadlines.append(call._first_chunk_stale_timeout)
        monkeypatch.setattr(helpers._StreamingCall, "_resolve_first_chunk_timeout", _spy)

    def _client(self, **_kwargs):
        self.aborted.clear()
        client = MagicMock()
        client.chat.completions.create = self._create
        return client

    def _create(self, **kwargs):
        self.models.append(kwargs["model"])
        if kwargs["model"] != "primary-model":
            delta = SimpleNamespace(content="done", tool_calls=None, reasoning_content=None, reasoning=None)
            return iter([SimpleNamespace(model=kwargs["model"], usage=None, choices=[
                SimpleNamespace(index=0, delta=delta, finish_reason="stop")])])
        if self.script and (error := self.script.pop(0)) is not None:
            raise error
        assert self.aborted.wait(20), "the watchdog never aborted the hung request"
        raise GeminiAPIError(_BROKEN_PIPE) from httpx.ReadError("[Errno 32] Broken pipe")


def _run_turn(monkeypatch, *, fallback, script=()):
    monkeypatch.setenv(_ENV, "1,2")
    monkeypatch.setattr("agent.turn_api_error.compute_error_backoff", lambda *a, **k: 0)
    agent = _agent(fallback_model=fallback)
    agent._api_max_retries = 3
    # Streaming is only chosen for a turn that has a consumer.
    agent.stream_delta_callback = lambda *_: None
    notices = []
    monkeypatch.setattr(agent, "_emit_status_kind", lambda kind, text, **k: notices.append(str(text)))
    wire = _HungWire(agent, monkeypatch, script)
    fb_client = MagicMock(base_url="https://fallback.example.invalid/v1", api_key="fallback-key")
    with (patch("agent.auxiliary_client.resolve_provider_client", return_value=(fb_client, "fallback-model")),
          patch("agent.turn_recovery_autorecover.auto_recover_after_exhaustion", return_value=None)):
        result = agent.run_conversation("hi")
    return agent, wire, notices, result


_FALLBACK = [{"provider": "custom", "model": "fallback-model",
              "base_url": "https://fallback.example.invalid/v1", "api_key": "fallback-key"}]


def test_two_first_chunk_stalls_switch_to_the_fallback(monkeypatch):
    agent, wire, notices, result = _run_turn(monkeypatch, fallback=_FALLBACK)
    assert wire.models == ["primary-model", "primary-model", "fallback-model"]
    assert wire.deadlines == [1.0, 2.0]
    assert result["final_response"] == "done"
    assert any("(request timeout: no first chunk within 2s)" in n for n in notices), notices
    assert agent._first_chunk_timeouts == 0


def test_unrelated_failure_does_not_advance_the_step(monkeypatch):
    _, wire, _, _ = _run_turn(
        monkeypatch, fallback=_FALLBACK, script=[_wrapped("Service Unavailable", None, status_code=503)])
    assert wire.deadlines == [1.0, 1.0]


def test_without_fallback_the_third_attempt_uses_the_last_step(monkeypatch):
    _, wire, _, result = _run_turn(monkeypatch, fallback=None)
    assert wire.models == ["primary-model"] * 3 and wire.deadlines == [1.0, 2.0, 2.0]
    assert result["failed"]
