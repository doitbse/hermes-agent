"""``before_final`` stop gate: a hook can send a final answer back for a rewrite; the rejected draft
reaches the model but is never emitted to the user, and the retries are bounded."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.turn_stop_gates import apply_stop_gates
from run_agent import AIAgent


def _response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           model="test/model", usage=None)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        instance = AIAgent(
            session_id="before-final-test", api_key="test-key", base_url="https://example.invalid/v1",
            provider="openai-compat", model="test/model", max_iterations=10, quiet_mode=True,
            skip_context_files=True, skip_memory=True, platform="slack",
        )
    instance._cached_system_prompt = "stable test prompt"
    instance._session_db = None
    instance.save_trajectories = False
    instance.compression_enabled = False
    instance._cleanup_task_resources = lambda *_a, **_kw: None
    instance._save_trajectory = lambda *_a, **_kw: None
    return instance


def _script(agent, replies):
    """Model returns ``replies`` in order; records every request's messages."""
    requests, it = [], iter(replies)

    def call(api_kwargs):
        requests.append([dict(m) for m in api_kwargs["messages"]])
        return _response(next(it))

    agent._interruptible_api_call = call
    return requests


def _run(agent, user, hook):
    calls, interims = [], []
    agent._emit_interim_assistant_message = lambda msg: interims.append(msg)

    def invoke(name, **kw):
        if name != "before_final":
            return []
        calls.append(kw)
        return [hook(kw)]

    with (
        patch("hermes_cli.plugins.has_hook", side_effect=lambda name: name == "before_final"),
        patch("hermes_cli.plugins.invoke_hook", side_effect=invoke),
    ):
        result = agent.run_conversation(user)
    return result, calls, interims


def _reject_draft(kw):
    return {"action": "continue", "message": "fix the heading"} if kw["response"] == "draft" else None


def test_rejected_draft_is_hidden_from_user_but_seen_by_model(agent):
    requests = _script(agent, ["draft", "fixed"])
    result, calls, interims = _run(agent, "hi", _reject_draft)

    assert result["final_response"] == "fixed"
    assert interims == []  # the draft never reaches the platform as an interim message
    # Retry request: the model sees its draft followed by the correction.
    tail = [(m["role"], m["content"]) for m in requests[1][-2:]]
    assert tail == [("assistant", "draft"), ("user", "fix the heading")]
    assert all("display_kind" not in m for m in requests[1])  # wire bytes carry no UI keys
    # Transcript keeps the draft (hidden from history loads); the synthetic note is stripped.
    draft = next(m for m in result["messages"] if m.get("content") == "draft")
    assert draft["display_kind"] == "hidden"
    assert not any(m.get("_before_final_synthetic") for m in result["messages"])
    assert calls[0]["platform"] == "slack" and calls[0]["is_subagent"] is False
    assert (calls[0]["attempt"], calls[0]["max_attempts"]) == (0, 2)


def test_retries_are_capped_then_the_answer_ships(agent):
    requests = _script(agent, ["draft 1", "draft 2", "draft 3", "unused"])
    result, calls, _ = _run(agent, "hi", lambda kw: {"action": "continue", "message": "again"})

    assert result["final_response"] == "draft 3"
    assert len(requests) == 3 and [c["attempt"] for c in calls] == [0, 1]


def test_retry_cap_is_configurable(agent, monkeypatch):
    requests = _script(agent, ["draft", "unused"])
    with patch("agent.verify_hooks.max_before_final_retries", return_value=0):
        result, calls, _ = _run(agent, "hi", _reject_draft)

    assert result["final_response"] == "draft" and len(requests) == 1 and calls == []


@pytest.mark.parametrize("silent", ["NO_REPLY", "[SILENT]"])
def test_silent_answers_skip_the_hook(agent, silent):
    _script(agent, [silent])
    _result, calls, _ = _run(agent, "hi", _reject_draft)
    assert calls == []


def _gate_agent(**extra):
    interims = []
    agent = SimpleNamespace(**{
        "session_id": "s", "platform": "slack", "model": "m", **extra})
    agent.__dict__.update(
        _interim_content_was_streamed=lambda _t: False,
        _emit_interim_assistant_message=interims.append,
        _flush_messages_to_session_db=lambda *_a: None,
    )
    return agent, interims


def _gate(agent, response):
    messages = [{"role": "user", "content": "q"}]
    verdict = apply_stop_gates(
        agent, {"role": "assistant", "content": response}, final_response=response, messages=messages,
        conversation_history=[], pending_verification_response=None,
        pending_verification_response_previewed=False,
    )
    return verdict, messages


@pytest.mark.parametrize("response", ["", "   ", None])
def test_empty_answers_skip_the_hook(response):
    agent, _ = _gate_agent()
    with patch("hermes_cli.plugins.has_hook", return_value=True), \
         patch("hermes_cli.plugins.invoke_hook", return_value=[{"action": "continue", "message": "x"}]) as inv:
        verdict, _ = _gate(agent, response)
    assert not verdict.continue_turn
    assert not [c for c in inv.call_args_list if c.args[0] == "before_final"]


def test_subagent_flag_is_passed_to_hooks():
    agent, _ = _gate_agent(platform="subagent", _delegate_depth=1)
    with patch("hermes_cli.plugins.has_hook", side_effect=lambda n: n == "before_final"), \
         patch("hermes_cli.plugins.invoke_hook", return_value=[]) as inv:
        _gate(agent, "answer")
    assert inv.call_args.kwargs["is_subagent"] is True


def test_pre_verify_still_runs_first_and_emits_its_interim():
    agent, interims = _gate_agent(_turn_file_mutation_paths={"a.py"}, _resolved_is_coding=True)

    def invoke(name, **_kw):
        return [{"action": "continue", "message": f"{name} says no"}]

    with patch("hermes_cli.plugins.has_hook", return_value=True), \
         patch("hermes_cli.plugins.invoke_hook", side_effect=invoke), \
         patch("agent.verify_hooks.max_verify_nudges", return_value=2):
        verdict, messages = _gate(agent, "done")
    assert verdict.continue_turn
    assert messages[-1]["content"] == "pre_verify says no" and messages[-1]["_pre_verify_synthetic"]
    assert [m["content"] for m in interims] == ["done"] and "display_kind" not in messages[-2]
    assert agent._pre_verify_nudges == 1 and not getattr(agent, "_before_final_retries", 0)
