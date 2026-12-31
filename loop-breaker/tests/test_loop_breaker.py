"""Tests for loop-breaker: the pure loop logic and the hook wiring against a fake ctx.

Run from the plugin folder: python3 -m pytest tests/ -q  (or uv run pytest tests/ -q)
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import loopbreaker  # noqa: E402  (pure logic, no Hermes imports)


def load_plugin():
    """Load __init__.py as a synthetic package, the way Hermes's plugin loader does,
    so its relative imports resolve."""
    name = "loop_breaker_under_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- pure logic: the loop-shape detector -----------------------------------------------------

# The Dec 31 incident shape: a small set of short lines cycling ("Now." / "Outputting." /
# "OK." / ...). Reconstructed from the screenshot; the reasoning tail the host cut was
# longer, but this is the visible shape of the same degeneration.
_INCIDENT_CYCLE = [
    "Now.", "Outputting.", "OK.", "Let me emit.", "I'll make the call.", "Here.",
    "Now.", "OK.", "Emitting.", "Making it.", "Now.", "Outputting.", "OK.",
    "I'm emitting.", "Let me make the tool call.", "Here.", "Now.", "OK.",
    "Outputting.", "I'll emit",
]
INCIDENT = "\n".join(_INCIDENT_CYCLE * 3)  # 60 lines, past the 400-char floor


def test_cycling_short_lines_is_a_loop():
    assert loopbreaker.loop_signature(INCIDENT)


def test_same_line_run_is_a_loop():
    assert loopbreaker.loop_signature("Now.\n" * 80)


def test_long_window_echo_is_a_loop():
    unit = "The quick brown fox jumps over the lazy dog again and again. "
    assert loopbreaker.loop_signature(unit * 50)


def test_short_text_never_flags():
    assert not loopbreaker.loop_signature("Now.\nOK.\nHere.\n")


def test_prose_is_not_a_loop():
    lines = [
        "The deployment went smoothly and all metrics stayed within range.",
        "We updated the configuration before running the migration step.",
        "Health checks passed on all three nodes without intervention.",
        "The on-call engineer acknowledged the change at midnight.",
        "No customer impact was reported during the rollout window.",
        "Dashboards showed normal latency across every region.",
        "The rollback plan was reviewed and deemed unnecessary.",
        "A short incident summary will follow on Monday morning.",
        "Customers on the legacy tier were migrated without notice.",
        "The database connection pool stayed well below its limit.",
        "Cache hit rates improved after the configuration change.",
        "The team scheduled a follow-up review for next quarter.",
        "Monitoring alerts remained silent throughout the evening.",
        "The change window closed earlier than expected tonight.",
        "Security scans completed without any new findings.",
    ]
    prose = "\n".join(lines * 3)  # 45 lines, 15 distinct: legitimate reuse, not a loop
    assert len(prose) > 400
    assert not loopbreaker.loop_signature(prose)


def test_code_is_not_a_loop():
    code = ""
    for i in range(60):
        code += (f"def handler_{i}(request, context):\n"
                 f"    value = compute_{i}(request.payload)\n"
                 f"    if value is None:\n"
                 f"        return respond_{i}(400, 'missing')\n"
                 f"    return respond_{i}(200, value)\n\n")
    assert len(code) > 2000
    assert not loopbreaker.loop_signature(code)


def test_varied_table_rows_are_not_a_loop():
    rows = "".join(f"| user_{i:03d} | alice{i}@example.com | {i * 7} | active |\n"
                   for i in range(40))
    assert len(rows) > 400
    assert not loopbreaker.loop_signature(rows)


# --- pure logic: the steer decision ------------------------------------------------------------

BASE = dict(failed=True, interrupted=False, turn_exit_reason="truncated",
            watcher_confirmed=False, tool_calls_this_turn=0, keep_going_armed=False,
            steers_so_far=0, max_steers=2, state="armed")


def steer(**over):
    return loopbreaker.decide_steer(**{**BASE, **over})


def test_confirmed_loop_steers():
    assert steer(watcher_confirmed=True) == (True, "watcher_confirmed")


def test_truncated_without_tools_steers():
    assert steer() == (True, "truncated_no_tools")


def test_interrupt_never_steers():
    assert steer(interrupted=True) == (False, "user_interrupt")


def test_disarmed_session_never_steers():
    assert steer(state="disarmed") == (False, "disarmed")


def test_cap_stops_steering():
    assert steer(steers_so_far=2) == (False, "cap")


def test_keep_going_armed_defers():
    assert steer(keep_going_armed=True) == (False, "deferred_to_keep_going")


def test_not_failed_never_steers():
    assert steer(failed=False) == (False, "not_failed")


def test_other_exit_reasons_never_steers():
    assert steer(turn_exit_reason="budget_exhausted") == (False, "not_truncation")


def test_unconfirmed_with_tools_never_steers():
    assert steer(tool_calls_this_turn=3) == (False, "unconfirmed")


def test_message_tells_the_model_to_act_and_not_reemit():
    msg = loopbreaker.steering_message()
    assert "repetition loop" in msg
    assert "re-emit" in msg
    assert "make the tool call now" in msg


# --- wiring: hooks and commands against a fake ctx --------------------------------------------

class FakeState:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class FakeCtx:
    def __init__(self, config=None, inject_result=True):
        self.state = FakeState()
        self.commands = {}
        self.hooks = {}
        self.config = config or {}
        self.injected = []
        self.inject_result = inject_result

    def register_command(self, name, fn, **_kw):
        self.commands[name] = fn

    def register_hook(self, name, fn, **_kw):
        self.hooks.setdefault(name, []).append(fn)

    def get_config(self, key, default=None):
        return self.config.get(key, default)

    def inject_message(self, text, **_kw):
        self.injected.append(text)
        return self.inject_result


class FakeTimer:
    """Records (delay, fn) instead of waiting; the test fires fn itself."""

    pending = []

    def __init__(self, delay, fn):
        self.delay, self.fn = delay, fn
        self.daemon = False
        FakeTimer.pending.append(self)

    def start(self):
        pass

    def cancel(self):
        pass


def make_plugin(config=None, home=None, inject_result=True):
    FakeTimer.pending = []
    ctx = FakeCtx(config, inject_result)
    plugin = load_plugin()
    lb = plugin.LoopBreaker(ctx, home=home, timer_factory=FakeTimer)
    ctx.register_command("loopbreaker", lb.command)
    for hook, fn in {"on_session_end": lb.turn_ended, "on_stream_delta": lb.stream_delta,
                     "on_stream_start": lb.stream_start, "post_tool_call": lb.tool_done}.items():
        ctx.register_hook(hook, fn)
    return ctx, lb, plugin


def failed_turn(ctx, session="s1", **over):
    kwargs = dict(session_id=session, completed=False, failed=True, interrupted=False,
                  turn_exit_reason="truncated")
    kwargs.update(over)
    for fn in ctx.hooks.get("on_session_end", []):
        fn(**kwargs)


def feed_loop(ctx, session="s1", turn="t1", delta="Now.\n"):
    for fn in ctx.hooks.get("on_stream_start", []):
        fn(session_id=session, turn_id=turn)
    for fn in ctx.hooks.get("on_stream_delta", []):
        fn(session_id=session, turn_id=turn, delta=delta, kind="text")


def fire_timers():
    for timer in FakeTimer.pending:
        timer.fn()
    FakeTimer.pending = []


def test_register_wires_the_expected_surface():
    ctx = FakeCtx()
    plugin = load_plugin()
    plugin.register(ctx)
    assert "loopbreaker" in ctx.commands
    for name in ("on_session_end", "on_stream_delta", "on_stream_start", "post_tool_call"):
        assert name in ctx.hooks, name


def test_confirmed_loop_steers_after_the_cut():
    ctx, lb, _ = make_plugin()
    feed_loop(ctx)
    failed_turn(ctx)
    fire_timers()
    assert len(ctx.injected) == 1
    assert "repetition loop" in ctx.injected[0]


def test_truncated_without_tools_steers():
    ctx, lb, _ = make_plugin()
    failed_turn(ctx)
    fire_timers()
    assert len(ctx.injected) == 1


def test_tools_in_the_turn_block_the_unconfirmed_fallback():
    ctx, lb, _ = make_plugin()
    for fn in ctx.hooks.get("post_tool_call", []):
        fn(session_id="s1")
    failed_turn(ctx)
    fire_timers()
    assert ctx.injected == []


def test_interrupt_never_steers():
    ctx, lb, _ = make_plugin()
    feed_loop(ctx)
    failed_turn(ctx, interrupted=True)
    fire_timers()
    assert ctx.injected == []


def test_cap_gives_up_after_two_steers():
    ctx, lb, _ = make_plugin()
    failed_turn(ctx); fire_timers()
    failed_turn(ctx); fire_timers()
    assert len(ctx.injected) == 2
    failed_turn(ctx); fire_timers()
    assert len(ctx.injected) == 2
    assert lb.data["s1"]["state"] == "gave up"


def test_successful_turn_resets_the_counter():
    ctx, turn, _ = make_plugin()
    failed_turn(ctx); fire_timers()
    for fn in ctx.hooks.get("on_session_end", []):
        fn(session_id="s1", completed=True, failed=False, interrupted=False)
    failed_turn(ctx); fire_timers()
    assert len(ctx.injected) == 2  # the counter reset, so this steer is a fresh first


def test_keep_going_armed_defers(tmp_path):
    (tmp_path / "keep-going.json").write_text(json.dumps({"s1": {"state": "armed"}}))
    ctx, lb, _ = make_plugin(home=tmp_path)
    feed_loop(ctx)
    failed_turn(ctx)
    fire_timers()
    assert ctx.injected == []


def test_off_command_disables_steering():
    ctx, lb, _ = make_plugin()
    ctx.commands["loopbreaker"]("off", session_id="s1")
    feed_loop(ctx)
    failed_turn(ctx)
    fire_timers()
    assert ctx.injected == []


def test_injection_refusals_count_toward_the_cap():
    ctx, lb, _ = make_plugin(inject_result=False)
    failed_turn(ctx); fire_timers()
    failed_turn(ctx); fire_timers()
    failed_turn(ctx); fire_timers()
    assert len(ctx.injected) == 2  # two attempts, both refused; the third hit the cap
    assert lb.data["s1"]["state"] == "gave up"


def test_status_reports_state_and_count():
    ctx, lb, _ = make_plugin()
    failed_turn(ctx); fire_timers()
    out = ctx.commands["loopbreaker"]("status", session_id="s1")
    assert "armed" in out and "1/2" in out
