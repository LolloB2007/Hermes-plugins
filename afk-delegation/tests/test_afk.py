"""Tests for afk-delegation: the pure decision logic and the hook wiring against a fake ctx.

Run from the plugin folder: python3 -m pytest tests/ -q  (or uv run pytest tests/ -q)
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import afk  # noqa: E402  (pure logic, no Hermes imports)


def load_plugin():
    """Load __init__.py as a synthetic package, the way Hermes's plugin loader does,
    so its relative imports resolve."""
    name = "afk_delegation_under_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- pure logic: what decision AFK makes ------------------------------------------------------

def test_decide_takes_the_first_choice():
    args = {"questions": [{"question": "Which database?", "choices": ["SQLite", "Postgres", "Other"]}]}
    assert afk.decide(args) == [("Which database?", "SQLite")]


def test_decide_strips_the_recommended_marker():
    args = {"questions": [{"question": "Mode?", "choices": ["Plan (Recommended)", "Code", "Other"]}]}
    assert afk.decide(args) == [("Mode?", "Plan")]


def test_decide_open_question_has_no_answer():
    args = {"questions": [{"question": "What should the project be called?"}]}
    assert afk.decide(args) == [("What should the project be called?", "")]


def test_decide_handles_the_tool_call_bridge():
    """clarify reached through the deferred tool_call bridge: arguments as a JSON string."""
    args = {"name": "clarify", "arguments": '{"questions": [{"question": "A?", "choices": ["x", "y"]}]}'}
    assert afk.decide(args) == [("A?", "x")]


def test_decide_garbage_is_empty():
    assert afk.decide(None) == []
    assert afk.decide({}) == []
    assert afk.decide({"questions": "no"}) == []
    assert afk.decide({"questions": [None, 3, {"question": "ok?", "choices": ["a"]}]}) == [("ok?", "a")]


def test_block_message_carries_the_decisions_and_the_no_reask_order():
    msg = afk.block_message([("Which database?", "SQLite"), ("Name?", "")])
    assert "Which database?" in msg and "SQLite" in msg
    assert "safest reversible" in msg  # the open question tells the model what to do
    assert "not asked" in msg
    assert "AFK decisions" in msg      # the report obligation


def test_report_seen():
    assert afk.report_seen("Done.\n\nAFK decisions\n- X → Y")
    assert not afk.report_seen("Done, nothing to report")
    assert not afk.report_seen(None)
    assert not afk.report_seen("")


# --- wiring: hooks and commands against a fake ctx ---------------------------------------------

class FakeState:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class FakeCtx:
    def __init__(self, config=None):
        self.state = FakeState()
        self.commands = {}
        self.hooks = {}
        self.config = config or {}

    def register_command(self, name, fn, **_kw):
        self.commands[name] = fn

    def register_hook(self, name, fn):
        self.hooks.setdefault(name, []).append(fn)

    def get_config(self, key, default=None):
        return self.config.get(key, default)


def make_plugin(config=None):
    ctx = FakeCtx(config)
    plugin = load_plugin()
    plugin.register(ctx)
    return ctx, plugin


def hook(ctx, name, **kwargs):
    """Call every registered hook of one name, like Hermes's invoke_hook does."""
    results = []
    for fn in ctx.hooks.get(name, []):
        results.append(fn(**kwargs))
    return results


CLARIFY = {"questions": [{"question": "Which database?", "choices": ["SQLite", "Postgres"]}]}


def test_register_wires_the_expected_surface():
    ctx, _ = make_plugin()
    assert "afk" in ctx.commands
    for name in ("pre_llm_call", "pre_tool_call", "post_llm_call", "post_compaction",
                 "subagent_start", "on_session_delete"):
        assert name in ctx.hooks, name


def test_afk_off_by_default_clarify_goes_through():
    ctx, _ = make_plugin()
    assert hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1") == [None]


def test_afk_on_blocks_clarify_with_the_recommended_decision():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    results = hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1")
    directive = results[0]
    assert directive["action"] == "block"
    assert "SQLite" in directive["message"]
    # the decision is recorded for the end-of-turn report (the 'at' timestamp is an implementation detail)
    state = ctx.state.get("afk_conversations", default={})["s1"]
    assert [(d["q"], d["a"]) for d in state["decisions"]] == [("Which database?", "SQLite")]
    assert [(d["q"], d["a"]) for d in state["pending"]] == [("Which database?", "SQLite")]


def test_afk_on_injects_the_standing_note_once():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    first = hook(ctx, "pre_llm_call", session_id="s1")[0]
    second = hook(ctx, "pre_llm_call", session_id="s1")[0]
    assert first and "AFK delegation is ON" in first["context"]
    assert second is None  # not repeated every turn while nothing is pending


def test_pending_decisions_are_reminded_until_reported():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1")
    note = hook(ctx, "pre_llm_call", session_id="s1")[0]
    assert note and "Which database?" in note["context"] and "SQLite" in note["context"]
    # a reply that carries the report clears the pending list
    hook(ctx, "post_llm_call", session_id="s1", assistant_response="Done.\n\nAFK decisions\n- database → SQLite")
    assert hook(ctx, "pre_llm_call", session_id="s1")[0] is None


def test_a_new_decision_after_a_report_is_reminded_again():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1")
    hook(ctx, "post_llm_call", session_id="s1", assistant_response="AFK decisions\n- database → SQLite")
    hook(ctx, "pre_tool_call", tool_name="clarify",
         args={"questions": [{"question": "Which port?", "choices": ["8080", "9090"]}]}, session_id="s1")
    note = hook(ctx, "pre_llm_call", session_id="s1")[0]
    assert note and "Which port?" in note["context"] and "8080" in note["context"]
    # the first, already-reported decision is not in the reminder any more
    assert "Which database?" not in note["context"]


def test_state_survives_compaction_and_subagents():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1")
    # compaction: a new session id inherits the conversation
    hook(ctx, "post_compaction", session_id="s2", old_session_id="s1", kind="summarize")
    directive = hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s2")[0]
    assert directive and directive["action"] == "block"
    # subagents share the parent's AFK state
    hook(ctx, "subagent_start", parent_session_id="s2", child_session_id="c1")
    assert hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="c1")[0]["action"] == "block"


def test_afk_off_stops_blocking():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    ctx.commands["afk"]("off", session_id="s1")
    assert hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1") == [None]
    assert hook(ctx, "pre_llm_call", session_id="s1")[0] is None


def test_default_on_from_config():
    ctx, _ = make_plugin(config={"default_on": True})
    # no /afk command sent: the conversation starts AFK
    directive = hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1")[0]
    assert directive and directive["action"] == "block"


def test_other_tools_are_never_touched():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    assert hook(ctx, "pre_tool_call", tool_name="terminal", args={"command": "ls"}, session_id="s1") == [None]


def test_afk_status_reports_pending_decisions():
    ctx, _ = make_plugin()
    ctx.commands["afk"]("on", session_id="s1")
    hook(ctx, "pre_tool_call", tool_name="clarify", args=CLARIFY, session_id="s1")
    out = ctx.commands["afk"]("status", session_id="s1")
    assert "on" in out.lower() and "Which database?" in out and "SQLite" in out