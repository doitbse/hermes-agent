"""Local execute_code cells carry the current turn's HERMES_SESSION_* metadata, like terminal commands,
and a persistent kernel never keeps an earlier turn's values."""

import contextlib
import contextvars
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway import session_context
from terminal_backends.local import _inject_session_context_env, _sanitize_subprocess_env
from tools.code_execution_env import SESSION_ENV_ALLOWED, current_session_env
from tools.code_execution_tool import execute_code
from tools.code_kernel import _KERNELS, shutdown_all_kernels
from tests.waiting import wait_until

SECRETS = ("OPENAI_API_KEY", "DATABASE_URL", "CUSTOM_API_KEY", "HERMES_SECRET_TOKEN")
TURN_1 = {
    "platform": "slack", "chat_id": "C01234567", "thread_id": "1700000000.000100",
    "message_id": "1700000000.000200", "user_id": "U01111111", "actor_id": "U01111111",
    "session_key": "agent:main:slack:C01234567", "session_id": "session-1",
}
# What a process started by the cell inherits, not what the kernel's own os.environ claims.
DUMP = """
import json, subprocess, sys
print(subprocess.run([sys.executable, "-c", "import json, os; print(json.dumps(dict(os.environ)))"],
                     capture_output=True, text=True, check=True).stdout)
"""


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(session_context, "_session_context_engaged", False)
    for name in SESSION_ENV_ALLOWED:
        monkeypatch.delenv(name, raising=False)
    shutdown_all_kernels()
    yield
    shutdown_all_kernels()


@contextlib.contextmanager
def _one_conversation():
    # The owner is pinned: these turns share one conversation, so they share one kernel. A messaging
    # turn would also stop for approval, which has its own tests.
    with patch("tools.code_execution_tool._load_config", return_value={"mode": "strict", "timeout": 20}), \
            patch("approval.gate.check_execute_code_guard", return_value={"approved": True}), \
            patch("tools.code_kernel._resolve_owner", return_value="session-env-test"):
        yield


def _cell(code):
    with _one_conversation():
        result = json.loads(execute_code(code, task_id="session-env-test"))
    assert result["status"] == "success", result
    return result


def _turn(code, **session):
    """Run one cell in its own context, as a gateway turn does."""
    def body():
        session_context.reset_session_vars()
        if session:
            session_context.set_session_vars(**session)
        return _cell(code)
    return contextvars.Context().run(body)


def _session_part(env):
    return {k: v for k, v in env.items() if k.startswith("HERMES_SESSION_") or k in SESSION_ENV_ALLOWED}


def _terminal_session_env(**session):
    """What the terminal bridge gives a command of the same turn."""
    def body():
        session_context.reset_session_vars()
        if session:
            session_context.set_session_vars(**session)
        env = dict(os.environ)
        _inject_session_context_env(env)
        return _session_part(env)
    return contextvars.Context().run(body)


def _speaker(env):
    """How a downstream CLI names the speaker: only an ABSENT actor falls back to the user."""
    u = env.get("HERMES_SESSION_ACTOR_ID")
    return env.get("HERMES_SESSION_USER_ID", "") if u is None else u


def test_subprocess_sees_the_bound_session_and_no_secrets(monkeypatch):
    for name in SECRETS:
        monkeypatch.setenv(name, "must-not-leak")
    env = json.loads(_turn(DUMP, **TURN_1)["output"])
    assert {k: v for k, v in _session_part(env).items() if v} == {
        f"HERMES_SESSION_{name.removeprefix('session_').upper()}": value for name, value in TURN_1.items()}
    assert _session_part(env) == _terminal_session_env(**TURN_1)
    assert not set(SECRETS) & set(env) and "must-not-leak" not in env.values()


def test_an_empty_actor_stays_empty_and_an_unbound_one_stays_absent():
    """"" (a second speaker joined) must not read as absent, which scripts resolve to the user id."""
    assert _turn("print('warm')", **TURN_1)["output"].strip() == "warm"  # a real actor came before
    shared = {**TURN_1, "actor_id": "", "actor_name": ""}
    env = json.loads(_turn(DUMP, **shared)["output"])
    assert env["HERMES_SESSION_USER_ID"] == "U01111111"
    assert env["HERMES_SESSION_ACTOR_ID"] == "" and env["HERMES_SESSION_ACTOR_NAME"] == ""
    assert _speaker(env) == "" and _session_part(env) == _terminal_session_env(**shared)

    def only_the_user_bound():  # set_session_vars() binds an omitted actor to the user, so bind by hand
        session_context.engage_session_context()
        session_context.reset_session_vars()
        session_context._VAR_MAP["HERMES_SESSION_USER_ID"].set("U01111111")
        child_env = dict(os.environ)
        _inject_session_context_env(child_env)
        return json.loads(_cell(DUMP)["output"]), _session_part(child_env)
    env, terminal = contextvars.Context().run(only_the_user_bound)
    assert "HERMES_SESSION_ACTOR_ID" not in env and _speaker(env) == "U01111111"
    assert _session_part(env) == terminal == {"HERMES_SESSION_USER_ID": "U01111111"}


def test_a_second_sender_joining_the_running_turn_empties_the_actor():
    """The live path: the turn's event loses its sender while the bound actor id still names the first."""
    event = SimpleNamespace(user_id="")
    env = json.loads(_turn(DUMP, **TURN_1, turn_event=event)["output"])
    assert env["HERMES_SESSION_ACTOR_ID"] == "" and _speaker(env) == ""


def test_next_turn_on_the_same_kernel_drops_stale_values():
    first = _turn("import os\nos.environ['HERMES_SESSION_ACTOR_ID'] = 'U09999999'\n"
                  "os.environ['HERMES_SESSION_MADE_UP'] = 'x'\nos.environ['MY_OWN'] = 'kept'", **TURN_1)
    second = _turn(DUMP, **{**TURN_1, "message_id": "1700000000.000300", "user_id": "U02222222", "actor_id": ""})
    assert not first["kernel"]["reused"] and second["kernel"]["reused"]
    env = json.loads(second["output"])
    assert env["HERMES_SESSION_MESSAGE_ID"] == "1700000000.000300"
    assert env["HERMES_SESSION_USER_ID"] == "U02222222"
    assert env["HERMES_SESSION_ACTOR_ID"] == "" and "HERMES_SESSION_MADE_UP" not in env
    assert env["MY_OWN"] == "kept"  # the user's own variables still persist between cells
    third = _turn(DUMP, **{**TURN_1, "actor_id": "U02222222"})
    assert third["kernel"]["reused"]
    assert json.loads(third["output"])["HERMES_SESSION_ACTOR_ID"] == "U02222222"


def test_display_names_an_environment_cannot_hold_do_not_fail_the_cell():
    names = {"actor_name": "Al\x00ice", "chat_name": "ops\x00 \ud83d", "user_name": "\x00"}
    env = json.loads(_turn(DUMP, **TURN_1, **names)["output"])
    assert env["HERMES_SESSION_ACTOR_NAME"] == "Alice"
    assert env["HERMES_SESSION_CHAT_NAME"] == "ops ?"
    assert env["HERMES_SESSION_USER_NAME"] == ""  # nothing left of it, but still bound

    def terminal_child():  # terminal commands get the same names from the same bridge
        session_context.set_session_vars(**TURN_1, **names)
        child_env = dict(os.environ)
        _inject_session_context_env(child_env)
        subprocess.run([sys.executable, "-c", ""], env=child_env, check=True)
        return child_env
    assert contextvars.Context().run(terminal_child)["HERMES_SESSION_ACTOR_NAME"] == "Alice"


def test_idle_kernel_holds_no_session_metadata(tmp_path):
    """A thread a cell leaves running sees the session go when the cell ends; the user's variables stay."""
    report = tmp_path / "idle.json"
    first = _turn(f"""
import json, os, threading, time
os.environ["MY_OWN"] = "kept"
def watch():
    while "HERMES_SESSION_ID" in os.environ:
        time.sleep(0.01)
    with open({str(report) + ".part"!r}, "w") as f:
        json.dump(dict(os.environ), f)
    os.replace({str(report) + ".part"!r}, {str(report)!r})
threading.Thread(target=watch, daemon=True).start()
time.sleep(0.1)
print(os.environ["HERMES_SESSION_ID"])
""", **TURN_1)
    assert first["output"].strip() == "session-1"
    deadline = time.monotonic() + 5
    while not report.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert report.exists(), "the idle kernel kept the finished turn's session metadata"
    idle = json.loads(report.read_text())
    assert _session_part(idle) == {} and idle["MY_OWN"] == "kept"
    second = _turn(DUMP, **TURN_1)
    assert second["kernel"]["reused"]
    env = json.loads(second["output"])
    assert env["HERMES_SESSION_ID"] == "session-1" and env["MY_OWN"] == "kept"


@pytest.mark.parametrize("replacement", ["{}", "dict(os.environ)", "None"])
def test_a_cell_that_replaces_os_environ_gets_its_reply_and_a_fresh_kernel_follows(replacement):
    first = _turn(f"import os\nseen = os.environ['HERMES_SESSION_ACTOR_ID']\nos.environ = {replacement}\nprint(seen)",
                  **TURN_1)
    assert first["output"].strip() == "U01111111" and first["kernel"]["ended"]
    session = {"platform": "slack", "user_id": "U02222222", "actor_id": "", "session_id": "session-2"}
    second = _turn(DUMP, **session)
    assert not second["kernel"]["reused"] and second["kernel"]["state_lost"]
    env = json.loads(second["output"])
    assert _session_part(env) == _terminal_session_env(**session)
    assert not set(TURN_1.values()) - {"slack"} & set(env.values())
    assert _turn("print(1)", **session)["kernel"]["reused"]  # the replacement is an ordinary kernel


def _queued_behind(first_code, second_code, tmp_path):
    """Run two turns at once; the first cell ends only once the second waits for the same kernel."""
    started, release, results = tmp_path / "started", tmp_path / "release", {}
    second_session = {**TURN_1, "user_id": "U02222222", "actor_id": "", "session_id": "session-2"}
    hold = (f"import os, time\nopen({str(started)!r}, 'w').close()\n"
            f"while not os.path.exists({str(release)!r}):\n    time.sleep(0.01)\n")

    def turn(name, code, session):
        def body():
            session_context.reset_session_vars()
            session_context.set_session_vars(**session)
            results[name] = json.loads(execute_code(code, task_id="session-env-test"))
        thread = threading.Thread(target=contextvars.Context().run, args=(body,), daemon=True)
        thread.start()
        return thread

    with _one_conversation():  # patched once here: patching inside two threads would race
        threads = [turn("first", hold + first_code, TURN_1)]
        try:
            wait_until(started.exists, what="the first cell started")
            (kernel,) = _KERNELS.values()
            threads.append(turn("second", second_code, second_session))
            # Attached means it holds this kernel object; only kernel.lock, which the first cell has, is left.
            wait_until(lambda: kernel.attached == 2, what="the second cell queued on the kernel")
        finally:
            release.touch()
            for thread in threads:
                thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    return results["first"], results["second"], second_session


def test_a_cell_queued_on_a_kernel_that_gets_retired_runs_on_a_fresh_one(tmp_path):
    first, second, session = _queued_behind(
        "print(os.getpid())\nos.environ = dict(os.environ)",
        "import os\nprint(os.getpid())" + DUMP, tmp_path)
    assert first["status"] == "success" and first["kernel"]["ended"], first
    assert second["status"] == "success", second
    pid, dump = second["output"].split("\n", 1)
    assert pid != first["output"].strip()
    assert not second["kernel"]["reused"] and second["kernel"]["state_lost"]
    assert _session_part(json.loads(dump)) == _terminal_session_env(**session)


def test_a_stop_that_ends_the_kernel_does_not_start_the_queued_cell(tmp_path):
    ran, stopped = tmp_path / "ran", tmp_path / "release"
    with patch("tools.context.is_interrupted", side_effect=stopped.exists):
        first, second, _ = _queued_behind("time.sleep(20)", f"open({str(ran)!r}, 'w').close()", tmp_path)
    assert first["status"] == second["status"] == "interrupted", (first, second)
    assert not ran.exists() and not _KERNELS


def test_a_cell_that_kills_its_kernel_is_never_sent_again(tmp_path):
    ledger = tmp_path / "ledger"
    with _one_conversation():
        result = json.loads(execute_code(
            f"import os\nwith open({str(ledger)!r}, 'a') as f:\n    f.write('ran;')\nos._exit(1)",
            task_id="session-env-test"))
    assert result["status"] == "error" and ledger.read_text() == "ran;"


def test_a_retired_kernel_still_hands_over_its_full_output():
    result = _turn("import os\nos.environ = {}\nprint('x' * 1_200_000 + 'THE-END')", **TURN_1)
    with open(result["stdout_spill_path"], encoding="utf-8") as f:
        assert f.read().rstrip().endswith("THE-END")


def test_a_thread_replacing_os_environ_between_cells_cannot_lend_its_copy(tmp_path):
    """The copy holds the first turn's sender; the next cell must read its own, then retire the kernel."""
    done = tmp_path / "replaced"
    _turn(f"""
import os, threading, time
stale = dict(os.environ)
def swap():
    while "HERMES_SESSION_ID" in os.environ:
        time.sleep(0.01)
    os.environ = stale
    open({str(done)!r}, "w").close()
threading.Thread(target=swap, daemon=True).start()
""", **TURN_1)
    deadline = time.monotonic() + 5
    while not done.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert done.exists()
    second = _turn("print(os.environ['HERMES_SESSION_ACTOR_ID'])", **{**TURN_1, "actor_id": "U02222222"})
    assert second["output"].strip() == "U02222222"
    assert second["kernel"]["reused"] and second["kernel"]["ended"]
    assert not _turn("print(1)", **TURN_1)["kernel"]["reused"]


def test_a_native_putenv_does_not_reach_the_next_turn():
    _turn("import os\nos.putenv('HERMES_SESSION_ACTOR_ID', 'U09999999')")
    second = _turn(DUMP)
    assert second["kernel"]["reused"] and _session_part(json.loads(second["output"])) == {}


def test_process_mirror_counts_only_without_an_engaged_session_context(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_ID", "mirror-session")
    monkeypatch.setenv("HERMES_SESSION_UNLISTED", "x")
    assert contextvars.Context().run(current_session_env) == {"HERMES_SESSION_ID": "mirror-session"}
    session_context.engage_session_context()  # now the mirror may be another session's
    assert _session_part(json.loads(_turn(DUMP)["output"])) == {}
    with patch("tools.code_execution_env._bridge_session_context_vars"):  # not even when the bridge gives up
        assert contextvars.Context().run(current_session_env) == {}


def test_a_plugin_strip_entry_cannot_turn_an_empty_actor_into_an_absent_one():
    """Stripping only the actor would send scripts to the user id. Terminal bridges these names after its
    own plugin strip, so both tools keep every one of them."""
    shared = {**TURN_1, "actor_id": "", "actor_name": ""}

    def body():
        session_context.set_session_vars(**shared)
        return current_session_env(), _sanitize_subprocess_env({**os.environ, "VENDOR_TOKEN": "x"})
    with patch("agent.terminal_env_registry.plugin_strip_env_keys",
               return_value=SESSION_ENV_ALLOWED | {"VENDOR_TOKEN"}):
        env, terminal = contextvars.Context().run(body)
    assert "VENDOR_TOKEN" not in terminal  # the strip entry itself is live
    assert env["HERMES_SESSION_ACTOR_ID"] == "" and env["HERMES_SESSION_ACTOR_NAME"] == ""
    assert env["HERMES_SESSION_USER_ID"] == "U01111111" and _speaker(env) == ""
    assert env == _session_part(terminal)


@pytest.mark.parametrize("actor_id", ["", "U01"])
def test_a_plugin_strip_entry_withholds_the_process_mirror_but_not_a_bound_value(monkeypatch, actor_id):
    monkeypatch.setenv("HERMES_SESSION_ACTOR_ID", "mirror-actor")
    monkeypatch.setenv("HERMES_SESSION_USER_ID", "mirror-user")

    def body():
        session_context.set_session_vars(**{**TURN_1, "actor_id": actor_id})
        return current_session_env()
    with patch("agent.terminal_env_registry.plugin_strip_env_keys",
               return_value=frozenset({"HERMES_SESSION_ACTOR_ID"})):
        assert contextvars.Context().run(current_session_env) == {"HERMES_SESSION_USER_ID": "mirror-user"}
        assert contextvars.Context().run(body)["HERMES_SESSION_ACTOR_ID"] == actor_id


def test_a_secret_source_token_name_cannot_remove_an_empty_actor():
    names = frozenset({"HERMES_SESSION_ACTOR_ID", "HERMES_SESSION_ACTOR_NAME"})

    def body():
        session_context.set_session_vars(**{**TURN_1, "actor_id": "", "actor_name": ""})
        return current_session_env()
    with patch("tools.code_execution_env._bootstrap_token_env_now", return_value=names):
        env = contextvars.Context().run(body)
    assert env["HERMES_SESSION_ACTOR_ID"] == "" and env["HERMES_SESSION_ACTOR_NAME"] == ""


def test_a_name_configured_as_a_secret_source_token_is_withheld():
    def body():
        session_context.set_session_vars(**TURN_1)
        return current_session_env()
    with patch("tools.code_execution_env._bootstrap_token_env_now", return_value=frozenset({"HERMES_SESSION_KEY"})):
        env = contextvars.Context().run(body)
    assert "HERMES_SESSION_KEY" not in env and env["HERMES_SESSION_ID"] == "session-1"


@pytest.mark.parametrize("modules", [
    "tools.code_execution_env", "terminal_backends.local, tools.code_execution_env",
    "agent.session_client_env, tools.code_execution_env", "tools.code_kernel"])
def test_import_order_does_not_matter(modules):
    done = subprocess.run([sys.executable, "-c", f"import {modules}"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[2])
    assert done.returncode == 0, done.stderr


def test_allowlist_covers_every_name_terminal_bridges():
    """A name bridged into terminal commands but not here would make the two tools disagree."""
    assert SESSION_ENV_ALLOWED == set(session_context._VAR_MAP)
