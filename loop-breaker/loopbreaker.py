"""loop-breaker: pure logic — loop-shape detection, steer decision, steer message.

No Hermes imports: everything here is unit-testable in isolation (the plugin's
__init__.py does the wiring). The host's own repetition guard
(agent/repetition_guard.py) is deliberately conservative — it only acts at 16k chars
and cuts the stream. This module watches earlier and cheaper, on whatever text the
plugin can see, and decides when to steer after a cut.
"""

from __future__ import annotations

import math

# --- loop-shape detector ---------------------------------------------------------------------
# False negatives are cheap in v1 (the fallback heuristic in decide_steer covers them);
# false positives would flag legitimate output, so every detector needs a strong,
# loop-like signature. Constants mirror the host's ideas with cheaper floors.

MIN_TEXT_CHARS = 400        # below this, nothing is flagged (the host's floor too)
SAME_LINE_RUN = 5           # detector 1: this many consecutive identical non-empty lines
CYCLE_WINDOW_LINES = 24     # detector 2: lines inspected for the cycling-loop shape
CYCLE_MAX_DISTINCT = 12     # detector 2: distinct lines allowed in the window (~50%)
WINDOW_CHARS = 2000         # detector 3: minimum text length for the window scan
REPEAT_WINDOW = 60          # detector 3: window size (the host's too)
DOMINANCE_RATIO = 0.5       # detector 3: trailing coverage required
DISTINCT_LINE_RATIO = 0.5   # detector 3: legitimate repetitive output stays above this
TAIL_CHARS = 8000           # buffer bound: the plugin keeps the tail only


def loop_signature(tail: str) -> bool:
    """True when the accumulated stream text looks like a repetition loop."""
    if not tail or len(tail) < MIN_TEXT_CHARS:
        return False
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if _same_line_run(lines):
        return True
    if _low_distinct_ratio(lines):
        return True
    return _window_dominated(tail)


def _same_line_run(lines: list[str]) -> bool:
    """Detector 1: the same line emitted over and over ("OK." x N)."""
    run = 1
    for prev, cur in zip(lines, lines[1:]):
        run = run + 1 if cur == prev else 1
        if run >= SAME_LINE_RUN:
            return True
    return False


def _low_distinct_ratio(lines: list[str]) -> bool:
    """Detector 2: cycling loops — the Dec 31 shape, a small set of short lines
    repeating ("Now." / "Outputting." / "OK." / ...). Needs a full window: early in
    a loop the window still holds legitimate content and must not fire."""
    window = lines[-CYCLE_WINDOW_LINES:]
    if len(window) < CYCLE_WINDOW_LINES:
        return False
    return len(set(window)) <= CYCLE_MAX_DISTINCT


def _window_dominated(text: str) -> bool:
    """Detector 3: long echo loops — one 60-char window covering a majority of the
    text (the host's window-count idea, cheaper floor)."""
    n = len(text)
    if n < WINDOW_CHARS:
        return False
    tail = text[-TAIL_CHARS:]
    n = len(tail)
    needed = max(SAME_LINE_RUN, math.ceil(n * DOMINANCE_RATIO / REPEAT_WINDOW))
    counts: dict[str, int] = {}
    for i in range(n - REPEAT_WINDOW + 1):
        key = tail[i:i + REPEAT_WINDOW]
        count = counts.get(key, 0) + 1
        if count >= needed:
            return _distinct_lines_ok(tail)
        counts[key] = count
    return False


def _distinct_lines_ok(text: str) -> bool:
    """Legitimate repetitive output (distinct batch rows, templated YAML) must not
    qualify — the same guard the host's runaway check uses."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < SAME_LINE_RUN:
        return True  # no line structure: a single-line echo
    return len(set(lines)) <= len(lines) * DISTINCT_LINE_RATIO


# --- the steer decision ------------------------------------------------------------------------

def decide_steer(*, failed, interrupted, turn_exit_reason, watcher_confirmed,
                 tool_calls_this_turn, keep_going_armed, steers_so_far,
                 max_steers, state):
    """Whether to inject a steer for a just-ended turn. Returns (steer, reason).

    First match wins. A repetition cut stamps ``turn_exit_reason="truncated"``
    (agent/turn_truncation.py::end_turn default failure), which other truncation
    paths share — so the watcher confirmation, or the zero-tool fallback, decides.
    Bias: a false steer costs one retry turn; a missed steer costs a manual resend.
    """
    if interrupted:
        return False, "user_interrupt"
    if state != "armed":
        return False, "disarmed"
    if steers_so_far >= max_steers:
        return False, "cap"
    if keep_going_armed:
        return False, "deferred_to_keep_going"
    if not failed:
        return False, "not_failed"
    if turn_exit_reason != "truncated":
        return False, "not_truncation"
    if watcher_confirmed:
        return True, "watcher_confirmed"
    if tool_calls_this_turn == 0:
        return True, "truncated_no_tools"
    return False, "unconfirmed"


# --- the steer message --------------------------------------------------------------------------

STEER_MESSAGE = (
    "[Automatic message] Your last reply degenerated into a repetition loop and was cut "
    "off; the looped text was discarded and is not in your context. Do not try to re-emit "
    "or summarize it. Do not announce the next step — make the tool call now. If you are "
    "genuinely blocked, write the next step into the plan file (if any) and stop."
)


def steering_message() -> str:
    return STEER_MESSAGE
