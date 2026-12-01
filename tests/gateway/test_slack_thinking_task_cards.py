"""Slack thinking task cards: live 2-block context while running, folded plan on completion."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter

META = {"thread_ts": "100.1", "slack_team_id": "T1"}


def make_adapter(monkeypatch, extra=None, *, update_side_effect=None):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake", extra=extra or {"thinking_task_cards": True}))
    adapter._app = MagicMock()
    client = SimpleNamespace(
        api_call=AsyncMock(return_value={"ts": "stream-1"}),
        chat_postMessage=AsyncMock(return_value={"ts": "200.1"}),
        chat_update=AsyncMock(side_effect=update_side_effect, return_value={"ok": True}),
    )
    monkeypatch.setattr(adapter, "_get_client", Mock(return_value=client))
    return adapter, client


def block_texts(blocks):
    return [block["elements"][0]["text"] for block in blocks]


@pytest.mark.parametrize("extra,thinking,native", [
    ({"thinking_task_cards": True}, True, True),
    ({"thinkingTaskCards": "yes"}, True, True),
    ({"streaming": {"progress": {"thinking_task_cards": "true"}}}, True, True),
    ({"native_task_cards": True}, False, True),
    ({"thinking_task_cards": False}, False, False),
    ({}, False, False),
])
def test_thinking_flag_implies_native_gate(extra, thinking, native):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake", extra=extra))
    assert adapter.thinking_task_cards_enabled() is thinking
    assert adapter.native_task_cards_enabled() is native


@pytest.mark.asyncio
async def test_two_phase_lifecycle_posts_updates_then_folds_to_plan(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    running = [
        {"id": "thought_1", "kind": "thought", "title": "Check the read_file helper", "status": "complete",
         "details": "Check the read_file helper. It may cache stale paths."},
        {"id": "call-1", "kind": "tool", "title": "terminal - ls", "status": "in_progress"},
    ]
    assert (await adapter.send_native_task_card_progress("C1", running, metadata=META)).success
    post = client.chat_postMessage.await_args.kwargs
    assert post["thread_ts"] == "100.1" and post["channel"] == "C1"
    assert [block["type"] for block in post["blocks"]] == ["context", "context"]
    window, footer = block_texts(post["blocks"])
    # snake_case survives: no italic wrapper around the thought line
    assert window == "• Check the read_file helper"
    assert footer.startswith("⏳ *2 steps · ") and footer.endswith("Running: `terminal - ls`")

    thinking = running[:1] + [dict(running[1], status="complete"),
                              {"id": "thought_2", "kind": "thought", "title": "Now compare", "status": "in_progress"}]
    await adapter.send_native_task_card_progress("C1", thinking, metadata=META)
    update = client.chat_update.await_args.kwargs
    assert update["ts"] == "200.1"
    assert block_texts(update["blocks"])[1].endswith("Thinking...")
    client.api_call.assert_not_awaited()  # no chat.startStream / appendStream

    await adapter.stop_native_task_card_progress("C1", metadata=META)
    fold = client.chat_update.await_args.kwargs
    (plan,) = fold["blocks"]
    assert plan["type"] == "plan"
    assert plan["title"].startswith("Thought for ") and plan["title"].endswith("· 3 steps")
    assert fold["text"] == plan["title"]
    assert [task["title"] for task in plan["tasks"]] == [
        "💭 Check the read_file helper", "🔧 terminal - ls", "💭 Now compare"]
    assert all(task["status"] == "complete" for task in plan["tasks"])
    details = plan["tasks"][0]["details"]
    assert details["type"] == "rich_text"
    assert details["elements"][0]["elements"][0]["text"].startswith("Check the read_file helper. It may")
    assert "details" not in plan["tasks"][1]
    assert adapter._native_task_card_streams == {}


@pytest.mark.asyncio
async def test_window_prefers_last_six_thoughts_and_falls_back_to_tools(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    tools = [{"id": f"call-{i}", "title": f"tool_{i}", "status": "complete"} for i in range(8)]
    await adapter.send_native_task_card_progress("C1", tools, metadata=META)
    window = block_texts(client.chat_postMessage.await_args.kwargs["blocks"])[0]
    assert window.splitlines() == [f"• `tool_{i}`" for i in range(2, 8)]

    thoughts = [{"id": f"thought_{i}", "kind": "thought", "title": f"idea {i}", "status": "complete"} for i in range(9)]
    await adapter.send_native_task_card_progress("C1", tools + thoughts, metadata=META)
    window = block_texts(client.chat_update.await_args.kwargs["blocks"])[0]
    assert window.splitlines() == [f"• idea {i}" for i in range(3, 9)]


@pytest.mark.asyncio
async def test_fold_caps_plan_at_fifty_tasks_and_keeps_errors(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    tasks = [{"id": f"call-{i}", "title": f"step {i}", "status": "complete"} for i in range(60)]
    tasks[-1]["status"] = "error"
    await adapter.send_native_task_card_progress("C1", tasks, metadata=META)
    await adapter.stop_native_task_card_progress("C1", metadata=META)
    (plan,) = client.chat_update.await_args.kwargs["blocks"]
    assert len(plan["tasks"]) == 50
    assert plan["tasks"][0] == {"task_id": "omitted", "title": "(11 earlier steps omitted)", "status": "complete"}
    assert plan["tasks"][1]["task_id"] == "call-11"
    assert plan["tasks"][-1]["status"] == "complete"
    assert plan["tasks"][-1]["title"].startswith("⚠️ ")


@pytest.mark.asyncio
async def test_rejected_plan_folds_to_one_line_context(monkeypatch):
    calls = []

    async def update(**kwargs):
        calls.append(kwargs)
        if kwargs["blocks"][0]["type"] == "plan":
            raise RuntimeError("invalid_blocks")
        return {"ok": True}

    adapter, client = make_adapter(monkeypatch, update_side_effect=update)
    await adapter.send_native_task_card_progress("C1", [{"id": "a", "title": "x", "status": "complete"}], metadata=META)
    await adapter.stop_native_task_card_progress("C1", metadata=META)
    assert [c["blocks"][0]["type"] for c in calls] == ["plan", "context"]
    assert not calls[0]["text"].startswith("✓ ")  # plan block renders its own icon
    assert calls[-1]["text"].startswith("✓ Thought for ")  # one-line fallback adds its own
    assert block_texts(calls[-1]["blocks"]) == [calls[-1]["text"]]


@pytest.mark.asyncio
async def test_background_stream_is_a_separate_card_with_its_own_fold(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    client.chat_postMessage.side_effect = [{"ts": "200.1"}, {"ts": "300.1"}]
    tasks = [{"id": "sub_1_tool_1", "title": "web_search - docs", "status": "in_progress"}]
    await adapter.send_native_task_card_progress("C1", tasks, metadata=META)
    await adapter.send_native_task_card_progress(
        "C1", tasks, metadata=META, stream_suffix="d1", background_label="Background subagent")
    assert len(adapter._native_task_card_streams) == 2
    bg_post = client.chat_postMessage.await_args.kwargs
    assert bg_post["thread_ts"] == "100.1"
    assert block_texts(bg_post["blocks"])[1].startswith("🔄 *Background subagent*   ·   1 step · ")

    await adapter.stop_native_task_card_progress("C1", metadata=META, stream_suffix="d1")
    fold = client.chat_update.await_args.kwargs
    assert fold["ts"] == "300.1"
    assert fold["text"].startswith("Background subagent finished · ") and fold["text"].endswith("· 1 step")
    assert len(adapter._native_task_card_streams) == 1


@pytest.mark.asyncio
async def test_native_only_flag_keeps_stream_transport(monkeypatch):
    adapter, client = make_adapter(monkeypatch, {"native_task_cards": True})
    await adapter.send_native_task_card_progress("C1", [{"id": "a", "title": "x"}], metadata=META)
    await adapter.stop_native_task_card_progress("C1", metadata=META)
    assert [c.args[0] for c in client.api_call.await_args_list] == [
        "chat.startStream", "chat.appendStream", "chat.stopStream"]
    client.chat_postMessage.assert_not_awaited()


def test_thought_accumulator_and_task_card_state_events():
    from gateway.run_turn_progress import GatewayTurnProgressMixin
    from gateway.run_turn_thinking import ThoughtAccumulator

    acc = ThoughtAccumulator()
    evt1 = acc.feed("**Inspecting config**\nChecking how `show_reasoning` is resolved.")
    assert evt1["thought_id"] == "thought_1"
    assert evt1["title"] == "Inspecting config"
    assert evt1["live_title"].startswith("*Inspecting config*: Checking how `show_reasoning`")
    evt1b = acc.feed(" Also checking `interim_assistant_messages`.")
    assert evt1b["thought_id"] == "thought_1"
    # Post-stream full-buffer replay from _assistant_reasoning_text must not duplicate the thought.
    replay = acc.feed("**Inspecting config**\nChecking how `show_reasoning` is resolved. Also checking `interim_assistant_messages`.")
    assert len(replay["sections"]) == 1
    assert replay["details"].count("Checking how") == 1
    acc.boundary()
    evt2 = acc.feed("Second thought segment after tool boundary.")
    assert evt2["thought_id"] == "thought_2"
    interim = acc.interim("Brief interim commentary before tool run.")
    assert interim["thought_id"] == "interim_1"

    st = GatewayTurnProgressMixin._TaskCardState(adapter=None, thinking=True)
    assert st.apply_event(evt1b) is True
    assert st.tasks["thought_1"]["status"] == "in_progress"
    assert st.apply_event({"type": "tool.started", "tool_call_id": "c1", "tool_name": "terminal", "preview": "ls"})
    assert st.tasks["thought_1"]["status"] == "complete"
    assert st.tasks["c1"]["status"] == "in_progress"
    assert st.apply_event({"type": "tool.completed", "tool_call_id": "c1", "tool_name": "terminal", "is_error": False})
    assert st.tasks["c1"]["status"] == "complete"

    assert st.apply_event({"type": "subagent.start", "subagent_id": "sa1", "delegation_id": "d1", "goal": "verify build"})
    assert "sa1" in st.subagents_running
    assert st.apply_event({"type": "subagent.thinking", "subagent_id": "sa1", "preview": "Checking build logs."})
    assert st.tasks["thought_sub_sa1_1"]["kind"] == "thought"
    assert st.apply_event({"type": "subagent.tool", "subagent_id": "sa1", "tool_name": "terminal", "preview": "make test"})
    assert st.tasks["thought_sub_sa1_1"]["status"] == "complete"
    assert st.tasks["sub_sa1_tool_1"]["status"] == "in_progress"
    assert st.apply_event({"type": "subagent.complete", "subagent_id": "sa1", "status": "completed"})
    assert "sa1" not in st.subagents_running
    assert st.tasks["sub_sa1_tool_1"]["status"] == "complete"


def test_gemini_bold_headings_split_into_multiple_thought_rows():
    """Gemini-style thoughts: each bold heading starts a new section/row; the heading itself
    (not any clause after it) is the row's title, and the body becomes that row's details."""
    from gateway.run_turn_progress import GatewayTurnProgressMixin
    from gateway.run_turn_thinking import ThoughtAccumulator, parse_thought_sections

    text = ("**Reviewing PRs**\n\nChecking `repo/a`.\n\n"
            "**Finding root causes**\n\nFound bug in `prs-check.py`.")
    sections = parse_thought_sections(text)
    assert [s["title"] for s in sections] == ["Reviewing PRs", "Finding root causes"]
    assert sections[0]["details"] == "Checking `repo/a`."
    assert sections[1]["details"] == "Found bug in `prs-check.py`."

    acc = ThoughtAccumulator()
    evt = acc.feed(text)
    assert evt["title"] == "Reviewing PRs"
    assert len(evt["sections"]) == 2

    st = GatewayTurnProgressMixin._TaskCardState(adapter=None, thinking=True)
    st.apply_event(evt)
    assert st.tasks["thought_1"]["title"] == "Reviewing PRs"
    assert st.tasks["thought_1"]["status"] == "complete"
    assert st.tasks["thought_1_2"]["title"] == "Finding root causes"
    assert st.tasks["thought_1_2"]["status"] == "in_progress"


def test_claude_opus_unheaded_prose_uses_first_sentence_as_title():
    """Claude Opus thoughts have no bold headings: the first sentence becomes the title and is
    never repeated inside details; a single-sentence thought has no details at all."""
    from gateway.run_turn_thinking import parse_thought_sections

    sections = parse_thought_sections("Checking `config.yaml` first. Then we will inspect the service logs.")
    assert sections[0]["title"] == "Checking config.yaml first."
    assert sections[0]["details"] == "Then we will inspect the service logs."
    assert sections[0]["live_title"] == "Checking `config.yaml` first."

    single = parse_thought_sections("Just one sentence here.")
    assert single[0]["title"] == "Just one sentence here."
    assert single[0]["details"] == ""

    multi = parse_thought_sections(
        "First paragraph checks `thinking_task_cards`. It also verifies the flag.\n\n"
        "- bullet one\n- bullet two\n\n"
        "Second paragraph moves on to the test suite."
    )
    assert [s["title"] for s in multi] == [
        "First paragraph checks thinking_task_cards.",
        "Second paragraph moves on to the test suite.",
    ]
    assert "- bullet one" in multi[0]["details"]
    assert multi[1]["details"] == ""


@pytest.mark.asyncio
async def test_fold_tokenizes_markdown_details_and_strips_heading_from_title(monkeypatch):
    """Both scenarios above fold into ``plan`` rows: headings stay in the title (prefixed
    once with 💭), and `code` spans inside details become ``rich_text`` code-styled runs."""
    adapter, client = make_adapter(monkeypatch)
    tasks = [
        {"id": "thought_1", "kind": "thought", "title": "Reviewing PRs", "status": "complete",
         "details": "Checking `repo/a`."},
        {"id": "thought_1_2", "kind": "thought", "title": "Finding root causes", "status": "complete",
         "details": "Found bug in `prs-check.py`."},
    ]
    await adapter.send_native_task_card_progress("C1", tasks, metadata=META)
    await adapter.stop_native_task_card_progress("C1", metadata=META)
    (plan,) = client.chat_update.await_args.kwargs["blocks"]
    assert [t["title"] for t in plan["tasks"]] == ["💭 Reviewing PRs", "💭 Finding root causes"]
    details0 = plan["tasks"][0]["details"]["elements"][0]["elements"]
    assert {"type": "text", "text": "repo/a", "style": {"code": True}} in details0
    details1 = plan["tasks"][1]["details"]["elements"][0]["elements"]
    assert {"type": "text", "text": "prs-check.py", "style": {"code": True}} in details1


def test_trailing_mid_sentence_paragraph_stays_folded_and_partial_words_are_trimmed():
    """A new paragraph after a blank line is a token stub until its first sentence finishes: the
    previous paragraph's sentence stays the active title, and the stub rides in its details."""
    from gateway.run_turn_thinking import parse_thought_sections

    done = "I'm reviewing the retry loop. It backs off linearly."
    for stub in ("I'", "I'm mar", "I'm weighing whether"):
        sections = parse_thought_sections(f"{done}\n\n{stub}")
        assert [s["title"] for s in sections] == ["I'm reviewing the retry loop."]
        assert sections[0]["details"].endswith(stub)
    promoted = parse_thought_sections(f"{done}\n\nI'm weighing whether to cap it. Maybe")
    assert [s["title"] for s in promoted] == ["I'm reviewing the retry loop.", "I'm weighing whether to cap it."]

    live = parse_thought_sections("I'm checking the configu")[0]
    assert live["live_title"] == "I'm checking the…"
    assert live["title"] == "I'm checking the configu"  # folded plan rows keep the raw text
    assert parse_thought_sections("I'm checking the config,")[0]["live_title"] == "I'm checking the…"
    assert parse_thought_sections("I'm checking the config.")[0]["live_title"] == "I'm checking the config."

    headed = parse_thought_sections("**Tracing retries**\n\nI'm mar")[0]
    assert headed["live_title"] == "*Tracing retries*"
    headed = parse_thought_sections("**Tracing retries**\n\nI'm mapping callers. Next")[0]
    assert headed["live_title"] == "*Tracing retries*: I'm mapping callers."


def test_thought_accumulator_holds_token_stubs():
    from gateway.run_turn_thinking import ThoughtAccumulator

    acc = ThoughtAccumulator()
    assert acc.feed("I'") is None
    assert acc.feed("m mar") is None
    assert acc.feed("king the slow path in the scheduler")["live_title"] == "I'm marking the slow path in the…"
    assert ThoughtAccumulator().feed("Done.")["title"] == "Done."


def test_parallel_subagent_paragraphs_keep_one_row_per_segment():
    """Ten subagents each streaming 25 paragraphs: one row per (subagent, segment), the window
    shows the six that most recently finished a new sentence, and no stub ever renders."""
    from gateway.run_turn_progress import GatewayTurnProgressMixin
    from plugins.platforms.slack.task_cards import _window_text

    st = GatewayTurnProgressMixin._TaskCardState(adapter=None, thinking=True)
    sids = [f"sa{i}" for i in range(10)]
    bufs = dict.fromkeys(sids, "")
    for sid in sids:
        st.apply_event({"type": "subagent.start", "subagent_id": sid, "goal": f"task {sid}"})

    def push(sid, text):
        bufs[sid] += text
        st.apply_event({"type": "subagent.thinking", "subagent_id": sid, "preview": bufs[sid]})

    for p in range(25):
        for sid in sids:
            sep = "\n\n" if bufs[sid] else ""
            for chunk in (f"{sep}I'", "m mar", f"king {sid} step {p} as weighed. It", " holds."):
                push(sid, chunk)
                if any(t["kind"] == "thought" for t in st.all_tasks()):
                    lines = _window_text(st.all_tasks()).splitlines()
                    assert all(line.endswith(".") for line in lines), lines

    thoughts = [t for t in st.all_tasks() if t["kind"] == "thought"]
    assert len(thoughts) == len(sids)
    assert len(st.all_tasks()) == 2 * len(sids)  # one subagent row + one thought row each
    assert [t["owner"] for t in thoughts[-6:]] == sids[-6:]
    assert _window_text(st.all_tasks()).splitlines() == [
        f"• I'm marking {sid} step 24 as weighed." for sid in sids[-6:]]

    # The first subagent advancing re-enters the window's tail.
    push("sa0", "\n\nI'm closing out the first audit now. Done.")
    assert st.task_order[-1] == "thought_sub_sa0_1"
    assert _window_text(st.all_tasks()).splitlines()[-1] == "• I'm closing out the first audit now."


def _relay(monkeypatch, clock):
    from agent.subagents import progress as delegate_tool_progress
    from agent.subagents.progress import _ChildProgressRelay

    monkeypatch.setattr(delegate_tool_progress.time, "monotonic", lambda: clock[0])
    events = []

    def parent_cb(event_type, tool_name, preview, args, **kwargs):
        events.append((event_type, preview))

    relay = _ChildProgressRelay(0, "goal", None, parent_cb, 1, "sa1", None, 1, None, None, {})
    return relay, events


def test_child_relay_coalesces_first_reasoning_fragment(monkeypatch):
    clock = [100.0]
    relay, events = _relay(monkeypatch, clock)
    relay.on_reasoning("I'")
    relay.on_reasoning("m mar")
    assert events == []
    clock[0] += 0.5
    relay.on_reasoning("king the")
    assert events == []
    clock[0] += 0.6
    relay.on_reasoning(" path")
    assert events == [("subagent.thinking", "I'm marking the path")]

    # A short fragment is never lost: the flush relays it even before the interval.
    events.clear()
    relay._flush_reasoning()
    relay.on_reasoning("I'm che")
    relay._flush_reasoning()
    assert events == [("subagent.thinking", "I'm che")]

    # A complete sentence in one non-streamed call still relays immediately.
    events.clear()
    relay.on_reasoning("Checked the build.")
    assert events == [("subagent.thinking", "Checked the build.")]


def test_child_relay_flushes_reasoning_tail_on_text_and_thinking(monkeypatch):
    clock = [100.0]
    relay, events = _relay(monkeypatch, clock)
    relay.on_reasoning("I'm checking the retry budget for the worker.")
    relay.on_reasoning(" Then I'll compare")
    relay._on_text(None, "The answer", None, {})
    assert events == [
        ("subagent.thinking", "I'm checking the retry budget for the worker."),
        ("subagent.thinking", "I'm checking the retry budget for the worker. Then I'll compare"),
        ("subagent.text", "The answer"),
    ]

    events.clear()
    full = "First paragraph is done.\n\nSecond paragraph keeps going"
    relay.on_reasoning(full)
    relay.on_reasoning(" and finishes.")
    relay._on_thinking(None, "First paragraph is done.", None, {})
    assert events == [("subagent.thinking", full), ("subagent.thinking", full + " and finishes.")]

    # Fully sent already: the post-response summary must not clobber the streamed buffer.
    events.clear()
    relay.on_reasoning(full)
    relay._on_thinking(None, "First paragraph is done.", None, {})
    assert events == [("subagent.thinking", full)]

    # Nothing streamed for this segment: the summary is relayed as before.
    events.clear()
    relay._on_thinking(None, "Plain summary line", None, {})
    assert events == [("subagent.thinking", "Plain summary line")]



# ── silent turn exit: delete the card instead of folding it ─────────────────────────────


def _add_chat_delete(client):
    client.chat_delete = AsyncMock(return_value={"ok": True})
    return client


@pytest.mark.asyncio
async def test_stop_with_delete_removes_posted_card_instead_of_folding(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    _add_chat_delete(client)
    tasks = [{"id": "thought_1", "kind": "thought", "title": "Thinking", "status": "in_progress"}]
    await adapter.send_native_task_card_progress("C1", tasks, metadata=META)
    posted_ts = client.chat_postMessage.await_args and "200.1"
    client.chat_update.reset_mock()

    await adapter.stop_native_task_card_progress("C1", metadata=META, delete=True)

    client.chat_delete.assert_awaited_once_with(channel="C1", ts=posted_ts)
    client.chat_update.assert_not_awaited()
    assert not adapter._native_task_card_streams
    # Exactly-once: a later (default) stop must not resurrect a fold on the deleted card.
    await adapter.stop_native_task_card_progress("C1", metadata=META)
    client.chat_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_default_still_folds_and_never_deletes(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    _add_chat_delete(client)
    tasks = [{"id": "thought_1", "kind": "thought", "title": "Thinking", "status": "complete"}]
    await adapter.send_native_task_card_progress("C1", tasks, metadata=META)

    await adapter.stop_native_task_card_progress("C1", metadata=META)

    (plan,) = client.chat_update.await_args.kwargs["blocks"]
    assert plan["type"] == "plan"
    client.chat_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_with_delete_on_native_stream_skips_stop_stream(monkeypatch):
    adapter, client = make_adapter(monkeypatch, {"native_task_cards": True})
    _add_chat_delete(client)
    await adapter.send_native_task_card_progress(
        "C1", [{"id": "t1", "title": "web_search", "status": "in_progress"}], title="Working", metadata=META)
    stream_ts = next(iter(adapter._native_task_card_streams.values())).stream_ts
    assert stream_ts
    client.api_call.reset_mock()

    await adapter.stop_native_task_card_progress("C1", metadata=META, delete=True)

    client.chat_delete.assert_awaited_once_with(channel="C1", ts=stream_ts)
    assert not any(c.args and c.args[0] == "chat.stopStream" for c in client.api_call.await_args_list)


@pytest.mark.asyncio
async def test_stop_with_delete_before_anything_posted_is_a_noop(monkeypatch):
    from plugins.platforms.slack.adapter import _NativeTaskCardStream

    adapter, client = make_adapter(monkeypatch)
    _add_chat_delete(client)
    key = adapter._native_task_card_key("C1", None, META, "")
    stream = _NativeTaskCardStream.__new__(_NativeTaskCardStream)
    import asyncio
    stream.lock, stream.stopped, stream.stream_ts = asyncio.Lock(), False, ""
    stream.channel, stream.team_id = "C1", "T1"
    adapter._native_task_card_streams[key] = stream

    await adapter.stop_native_task_card_progress("C1", metadata=META, delete=True)

    client.chat_delete.assert_not_awaited()
    client.chat_update.assert_not_awaited()
    client.chat_postMessage.assert_not_awaited()
    assert not adapter._native_task_card_streams


def _progress_runner(silent: bool):
    from gateway.run_turn_progress import GatewayTurnProgressMixin
    from gateway.turn_context import TurnContext
    import queue

    ctx = TurnContext(
        source=SimpleNamespace(chat_id="C1"), progress_queue=queue.Queue(),
        _run_still_current=lambda: False, _progress_metadata=dict(META),
    )
    ctx._silent_turn_exit = silent

    class _Runner(GatewayTurnProgressMixin):
        _background_card_follow = False

        def __init__(self):
            self._ctx = ctx

        def _agent_interrupted(self):
            return False

    return _Runner()


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [True, False])
async def test_progress_cleanup_deletes_card_only_on_silent_turn_exit(monkeypatch, silent):
    adapter, client = make_adapter(monkeypatch)
    _add_chat_delete(client)
    await adapter.send_native_task_card_progress(
        "C1", [{"id": "thought_1", "kind": "thought", "title": "Thinking", "status": "complete"}], metadata=META)
    stop = AsyncMock(wraps=adapter.stop_native_task_card_progress)
    monkeypatch.setattr(adapter, "stop_native_task_card_progress", stop)

    await _progress_runner(silent)._send_native_task_card_progress(adapter)

    stop.assert_awaited_once()
    assert stop.await_args.kwargs.get("delete", False) is silent
    if silent:
        client.chat_delete.assert_awaited_once_with(channel="C1", ts="200.1")
    else:
        client.chat_delete.assert_not_awaited()
        assert client.chat_update.await_args.kwargs["blocks"][0]["type"] == "plan"


@pytest.mark.asyncio
async def test_progress_cleanup_falls_back_when_adapter_lacks_delete_kwarg():
    calls = []

    class _LegacyAdapter:
        async def stop_native_task_card_progress(self, chat_id, *, reply_to=None, metadata=None):
            calls.append((chat_id, reply_to, metadata))

    await _progress_runner(True)._send_native_task_card_progress(_LegacyAdapter())

    assert calls == [("C1", None, META)]


def _silence_predictor(allow_silence=None):
    from gateway.response_filters import silence_allowed
    from gateway.run_turn import GatewayTurnMixin
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    class _Runner(GatewayTurnPersistenceMixin):
        _run_agent_is_allowed_silence = GatewayTurnMixin._run_agent_is_allowed_silence

        def _silence_allowed_for_source(self, source, display_kind, reply_expected, agent_result):
            return silence_allowed(display_kind, reply_expected, allow_silence=allow_silence, agent_result=agent_result)

    return _Runner()


def _turn_ctx(reply_expected, *, is_bot=False):
    from gateway.turn_context import TurnContext
    return TurnContext(source=SimpleNamespace(chat_id="C1", is_bot=is_bot), reply_expected=reply_expected)


@pytest.mark.parametrize("response,reply_expected,allow,is_bot,expected", [
    ({"final_response": "NO_REPLY"}, False, None, False, True),
    ({"final_response": "[SILENT]"}, None, True, False, True),
    ({"final_response": "[SILENT]"}, True, True, False, True),  # room opt-in decides
    ({"final_response": "[SILENT]"}, True, None, True, True),  # bot peers expect no reply
    ({"final_response": "NO_REPLY"}, True, None, False, False),  # rejected: visible fallback follows
    ({"final_response": "[SILENT]"}, None, False, False, False),
    ({"final_response": "Here is the answer."}, False, None, False, False),
    ({"final_response": "NO_REPLY", "failed": True}, False, None, False, False),
    ({"final_response": "[SILENT]", "queued_terminal_reply_expected": True}, False, None, False, False),
    (None, False, None, False, False),
])
def test_silent_turn_exit_prediction_matches_delivery_verdict(response, reply_expected, allow, is_bot, expected):
    runner = _silence_predictor(allow)
    assert runner._run_agent_is_allowed_silence(response, _turn_ctx(reply_expected, is_bot=is_bot)) is expected


# ---------------------------------------------------------------------------
# Model label: primary model + reasoning effort in the footer and folded title
# ---------------------------------------------------------------------------

from plugins.platforms.slack import task_cards  # noqa: E402
from plugins.platforms.slack.task_cards import _NativeTaskCardStream  # noqa: E402


def _stream(model_label="", *, background=False, steps=34, started=0.0):
    stream = _NativeTaskCardStream(team_id="T1", channel="C1", thread_ts="100.1",
                                   is_background=background, model_label=model_label)
    stream.started_at, stream.step_count = started, steps
    return stream


def test_live_footer_with_and_without_model_label():
    blocks, _ = task_cards.live_blocks(_stream("gemini-4-neon @ medium"), now=248.0)
    assert block_texts(blocks)[-1] == "⏳ *34 steps · 4m 8s · gemini-4-neon @ medium*   ·   Thinking..."
    blocks, fallback = task_cards.live_blocks(_stream(), now=248.0)
    assert block_texts(blocks)[-1] == "⏳ *34 steps · 4m 8s*   ·   Thinking..."
    assert fallback == "34 steps · 4m 8s"


def test_folded_title_with_and_without_model_label():
    assert task_cards.folded_title(_stream("gemini-4-neon @ medium", steps=53), now=436.0) == (
        "Thought for 7m 16s · 53 steps · gemini-4-neon @ medium")
    assert task_cards.folded_title(_stream(steps=53), now=436.0) == "Thought for 7m 16s · 53 steps"
    assert len(task_cards.folded_title(_stream("m" * 400), now=1.0)) == task_cards._TITLE_CHARS


@pytest.mark.asyncio
async def test_metadata_model_label_reaches_footer_and_fold(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    meta = {**META, "model_label": "claude-opus-5-5 @ high"}
    tasks = [{"id": "call-1", "kind": "tool", "title": "terminal - ls", "status": "in_progress"}]
    assert (await adapter.send_native_task_card_progress("C1", tasks, metadata=meta)).success
    _window, footer = block_texts(client.chat_postMessage.await_args.kwargs["blocks"])
    assert " · claude-opus-5-5 @ high*" in footer
    await adapter.stop_native_task_card_progress("C1", metadata=meta)
    (plan,) = client.chat_update.await_args.kwargs["blocks"]
    assert plan["title"].endswith("· 1 step · claude-opus-5-5 @ high")


@pytest.mark.asyncio
async def test_background_card_ignores_model_label(monkeypatch):
    adapter, client = make_adapter(monkeypatch)
    tasks = [{"id": "call-1", "kind": "tool", "title": "terminal - ls", "status": "in_progress"}]
    await adapter.send_native_task_card_progress(
        "C1", tasks, metadata={**META, "model_label": "gemini-4-neon"}, stream_suffix=":bg:x")
    _window, footer = block_texts(client.chat_postMessage.await_args.kwargs["blocks"])
    assert "gemini-4-neon" not in footer
