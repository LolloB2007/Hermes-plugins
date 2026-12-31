"""loop-breaker: when a turn dies on a repetition cut, steers the model back on its own.

The host detects repetition loops mid-stream and cuts them (agent/repetition_guard.py);
what is missing is the recovery: today the turn dies and the user resends by hand. This
plugin injects a tailored steer after the cut and lets the model retry. It also watches
stream deltas (observe-only) to confirm the loop shape, and defers to keep-going when
that plugin is armed for the session — keep-going's FAILED nudge covers armed sessions
with plan context, so loop-breaker stays out of the way there.

State lives in the plugin's own ctx.state (survives restarts), keyed by session — the
same shape keep-going uses with its home file. /loopbreaker on|off|status arms,
disarms, or reports per session.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from pathlib import Path

try:  # Hermes loads this plugin as a package, so the relative import is the normal path.
    from .loopbreaker import decide_steer, loop_signature, steering_message
except ImportError:  # pragma: no cover
    # A test runner can load __init__.py directly as a top-level module (the hyphenated
    # plugin directory cannot form a valid package name). Make the sibling module
    # importable then.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from loopbreaker import decide_steer, loop_signature, steering_message

log = logging.getLogger("hermes_plugins.loop_breaker")

TAIL_CHARS = 8000
STATE_KEY = "***"
MAX_SESSIONS = 100  # prune bound: each entry is tiny, but ctx.state persists forever


class LoopBreaker:
    def __init__(self, ctx, home=None, timer_factory=None):
        self.ctx, self._home = ctx, home
        self._timer = timer_factory or threading.Timer
        self.lock = threading.RLock()
        self.data = ctx.state.get(STATE_KEY, default={}) or {}
        # per-turn watcher state (in-memory; cleared at every turn end)
        self.tails: dict[tuple[str, str], str] = {}
        self.confirmed: set[tuple[str, str]] = set()
        self.tools: dict[str, int] = {}
        self.timers: dict[str, object] = {}

    # --- state ---------------------------------------------------------------------------
    def save(self):
        self.ctx.state.set(STATE_KEY, self.data)

    def session_state(self, session_id):
        state = self.data.get(session_id)
        if state is None:
            state = {"state": "armed" if self.ctx.get_config("default_on", default=True)
                     else "disarmed", "steers": 0}
            self.data[session_id] = state
            self.save()
        return state

    def _prune(self):
        if len(self.data) <= MAX_SESSIONS:
            return
        ordered = sorted(self.data.items(), key=lambda kv: kv[1].get("seen_at", 0))
        for session_id, _ in ordered[:len(self.data) - MAX_SESSIONS]:
            self.data.pop(session_id, None)

    # --- hooks -------------------------------------------------------------------------
    def stream_start(self, session_id="", turn_id="", **_):
        with self.lock:
            self.tails.pop((session_id, turn_id), None)
            self.confirmed.discard((session_id, turn_id))

    def stream_delta(self, session_id="", turn_id="", delta="", kind="", **_):
        """Observe-only loop watcher. Never transforms or stops the stream — the host's
        own guard does the cutting; this only confirms the shape for the decision."""
        if not session_id or not delta:
            return
        key = (session_id, turn_id)
        with self.lock:
            tail = (self.tails.get(key, "") + delta)[-TAIL_CHARS:]
            self.tails[key] = tail
            if key not in self.confirmed and loop_signature(tail):
                self.confirmed.add(key)
                log.info("loop-breaker: loop shape confirmed session=%s turn=%s kind=%s chars=%s",
                         session_id, turn_id, kind, len(tail))

    def tool_done(self, session_id="", **_):
        if not session_id:
            return
        with self.lock:
            self.tools[session_id] = self.tools.get(session_id, 0) + 1

    def turn_ended(self, session_id="", completed=False, failed=False, interrupted=False,
                   turn_exit_reason=None, **_):
        if not session_id:
            return
        with self.lock:
            state = self.session_state(session_id)
            tools_this_turn = self.tools.pop(session_id, 0)
            confirmed = any(k[0] == session_id for k in self.confirmed)
            self._clear_session(session_id)
            state["seen_at"] = time.time()
            self._prune()
            if completed:
                if state.get("steers"):
                    state["steers"] = 0
                    self.save()
                return
            steer, reason = decide_steer(
                failed=failed, interrupted=interrupted,
                turn_exit_reason=turn_exit_reason or "",
                watcher_confirmed=confirmed,
                tool_calls_this_turn=tools_this_turn,
                keep_going_armed=self._keep_going_armed(session_id),
                steers_so_far=state.get("steers", 0),
                max_steers=self.ctx.get_config("max_steers", default=2),
                state=state.get("state", "armed"),
            )
            if not steer:
                if reason == "cap":
                    state["state"] = "gave up"
                    self.save()
                    log.warning("loop-breaker: gave up session=%s after %s steers",
                                session_id, state.get("steers"))
                else:
                    log.debug("loop-breaker: no steer session=%s reason=%s", session_id, reason)
                return
            state["steers"] = state.get("steers", 0) + 1
            state["last_steer_at"] = time.time()
            self.save()
            delay = self.ctx.get_config("steer_delay_secs", default=3)
            steers_n = state["steers"]
            timer = self._timer(delay, lambda: contextvars.copy_context().run(
                self.send, session_id, steers_n))
            timer.daemon = True
            self.timers[session_id] = timer
            timer.start()
            log.info("loop-breaker: steer %s/%s in %ss session=%s confirmed=%s tools=%s reason=%s",
                     steers_n, self.ctx.get_config("max_steers", default=2), delay,
                     session_id, confirmed, tools_this_turn, reason)

    def send(self, session_id, steers_n):
        """Fire the steer after the delay; re-check the state first (keep-going's
        pattern): a /loopbreaker off or a newer turn since the decision cancels it."""
        with self.lock:
            self.timers.pop(session_id, None)
            state = self.data.get(session_id)
            if not state or state.get("state") != "armed" or state.get("steers") != steers_n:
                return
        accepted = self.ctx.inject_message(steering_message())
        (log.info if accepted else log.warning)(
            "loop-breaker: steer %s session=%s", "accepted" if accepted else "REFUSED",
            session_id)

    def _clear_session(self, session_id):
        for key in [k for k in self.tails if k[0] == session_id]:
            self.tails.pop(key, None)
        for key in [k for k in self.confirmed if k[0] == session_id]:
            self.confirmed.discard(key)

    def _keep_going_armed(self, session_id):
        """Deference: keep-going's FAILED nudge already covers armed sessions with
        plan context, so loop-breaker stands down there. One-directional coupling —
        keep-going is not modified."""
        if not self.ctx.get_config("defer_to_keep_going", default=True):
            return False
        home = self._home
        if home is None:
            try:
                from hermes_constants import get_hermes_home
                home = get_hermes_home()
                self._home = home
            except Exception:
                return False
        try:
            data = json.loads((Path(home) / "keep-going.json").read_text())
            return data.get(session_id, {}).get("state") == "armed"
        except (OSError, ValueError):
            return False

    # --- command ------------------------------------------------------------------------
    def command(self, raw_args="", session_id="", **_):
        if not session_id:
            return "loop-breaker: no session yet. Send one message first."
        args = (raw_args or "").strip().lower()
        with self.lock:
            state = self.session_state(session_id)
            if args in ("", "status"):
                max_steers = self.ctx.get_config("max_steers", default=2)
                return (f"loop-breaker: {state.get('state')}, "
                        f"{state.get('steers', 0)}/{max_steers} steers used.")
            if args == "off":
                state["state"] = "disarmed"
                self.save()
                return "loop-breaker: off for this session."
            if args == "on":
                state["state"] = "armed"
                state["steers"] = 0
                self.save()
                return "loop-breaker: on."
        return "Usage: /loopbreaker [on|off|status]"


def register(ctx) -> None:
    lb = LoopBreaker(ctx)
    ctx.register_command("loopbreaker", lb.command,
                         description="Steer the model back when its reply loops",
                         args_hint="[on|off|status]")
    for hook, fn in {"on_session_end": lb.turn_ended, "on_stream_delta": lb.stream_delta,
                     "on_stream_start": lb.stream_start, "post_tool_call": lb.tool_done}.items():
        ctx.register_hook(hook, fn)
