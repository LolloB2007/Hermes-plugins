# loop-breaker — implementation plan

Status: plan, not yet implemented. Doability study: [`DOABILITY.md`](DOABILITY.md).
Target: Hermes Agent 1.0.6 (all source references below are `file:line` in that tree,
inspected on this machine at
`/Applications/Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent`).

## Goal

When a turn dies on a repetition cut, the model retries on its own with a tailored
steer — no manual resend. The host already detects and cuts the loop; loop-breaker
adds the missing recovery loop.

**v1.0 scope:** Layer 1 of the study (post-cut auto-recovery steering) plus the
Layer 2 stream watcher in observe-only mode (it disambiguates the trigger and lays
groundwork for early intervention). Layers 2-intervention and 3 (penalty middleware)
are explicitly out of scope for v1.

## Non-goals

- Mid-stream steering (no plugin API exists; stream hooks are immutable observers).
- Model switching after repeated loops (no plugin API; `ctx.models` is read-only).
- Changing keep-going. The deference rule is one-directional: loop-breaker reads
  keep-going's state, keep-going is not modified.

## Architecture

Two files, mirroring afk-delegation's split:

- `loopbreaker.py` — pure logic, no Hermes imports: the loop-shape detector, the
  steer decision, the steer message. Fully unit-testable.
- `__init__.py` — hook wiring, state file, command, against `ctx` (like afk-delegation
  and keep-going).

State: `loop-breaker.json` in the Hermes home (same pattern as keep-going's
`keep-going.json`), per session:

```json
{"<session_id>": {"state": "armed", "steers": 0, "last_steer_turn": "", "last_steer_at": 0}}
```

In-memory per turn: the stream watcher's text tail buffer and a `loop_confirmed`
flag, keyed by `(session_id, turn_id)`; tool-call counter per turn.

### Hooks

| Hook | Use |
|---|---|
| `on_session_end` | Trigger point. Fires per turn with `completed`, `failed`, `interrupted`, `conversation_id`, `turn_exit_reason` (`agent/turn_observer_lifecycle.py:27-43, 93`). |
| `on_stream_delta` | Observe-only loop watcher. Payload: `turn_id`, `iteration`, `session_id`, `model`, `provider`, `surface`, `delta`, `kind` (`agent/stream_delivery.py:429-436`). Async, bounded queue, off the token path (`agent/plugin_stream_hooks.py`). |
| `post_tool_call` | Tool-call counter per turn (kwargs carry session/turn ids via `tool_hook_ids`, `agent/inline_tool_executors.py:63-88` — confirm exact kwarg names at implementation). |
| `pre_llm_call` | Turn-start proxy: reset the tool counter (keep-going uses the same proxy). |

### Trigger decision (`loopbreaker.decide_steer`)

Verified host facts behind the conditions:

- A repetition cut ends the turn via `st.end_turn(user_response, error)` with the
  default `failure=("truncated", True)` (`agent/turn_truncation.py:231-234, 481-486`),
  stamped as `failure_reason="truncated"` (`agent/turn_failure_copy.py:48-52`); the
  observer derives `turn_exit_reason` from it.
- The partial is discarded and the looped text is never replayed
  (`agent/repetition_guard.py:25-29`, #112764) — the retry's request is clean, so a
  steer cannot re-seed the loop.
- `failed=True` reaches the hook because the observer computes it from the non-None
  error string even though the result dict carries `partial: True`
  (`agent/turn_observer_lifecycle.py:80-83`).

Decision table (first match wins):

| Condition | Result |
|---|---|
| `interrupted=True` | no steer — the user stopped it |
| session state not `armed` | no steer |
| `steers >= max_steers` | no steer, mark session `gave up` |
| keep-going armed for this session (`state == "armed"` in `keep-going.json`) | no steer — defer; keep-going's FAILED nudge covers it with plan context |
| `failed=False` | no steer |
| `turn_exit_reason != "truncated"` | no steer |
| watcher confirmed a loop shape for this turn | **steer** (high confidence) |
| zero tool calls in the failed turn | **steer** (fallback shape: truncated + no tools + not interrupted ≈ the announce-but-never-act loop; bias toward steering — a false steer costs one retry turn, a missed steer costs a manual resend) |
| otherwise | no steer, log the unconfirmed shape |

A successful turn (`completed=True`) resets `steers` to 0.

### Steering message

Injected as a user message via `ctx.inject_message` after a short delay (default 3s,
`steer_delay_secs`) so the turn has fully ended — keep-going's timer pattern, with a
re-check of state and turn at fire time. Draft:

```
[Automatic message] Your last reply degenerated into a repetition loop and was cut
off; the looped text was discarded and is not in your context. Do not try to re-emit
or summarize it. Do not announce the next step — make the tool call now. If you are
genuinely blocked, write the next step into the plan file (if any) and stop.
```

The message never contains looped text (host guarantee + deliberate design).

### Loop-shape detector (`loopbreaker.loop_signature`)

Observe-only in v1; marks `loop_confirmed` for the turn. High-confidence signatures
only — false positives would flag legitimate output:

1. The same non-empty line emitted ≥5 times consecutively (blank lines ignored) —
   the exact shape of the Dec 31 incident ("Now." / "Outputting." / "OK." / …).
2. Fallback: ≥2,000 chars where the trailing 60-char window repeats with ≥50%
   coverage (the host's window idea, cheaper constants; the host's own thresholds are
   `agent/repetition_guard.py:17-23`).

Buffer: keep the last ~8k chars per turn, drop on `on_stream_start`/turn end.
Reasoning-channel deltas require `plugins.stream_reasoning_deltas: true` (default
off) — the fallback heuristic covers the off case, so v1 does not require the config.

### Safety and caps

- `max_steers` per session: 2 (default), then `gave up` + log. Refusals
  (`inject_message` returning `False`) count toward the cap — no retry storms.
- Never on `interrupted=True`.
- Deference to keep-going when armed (above).
- Gateway mode: `plugins.entries.loop-breaker.allow_gateway_injection: true`
  (keep-going has the same entry, `config.yaml:127`); keyless injection is accepted
  by the gateway injector (`hermes_cli/plugins_injection.py:32-33`).

### Config (`plugins.entries.loop-breaker.settings`)

| Key | Default | Meaning |
|---|---|---|
| `default_on` | `true` | Profile-level default (the plugin is a safety net, on unless turned off) |
| `max_steers` | `2` | Per-session cap |
| `steer_delay_secs` | `3` | Delay between turn end and injection |
| `defer_to_keep_going` | `true` | Read `keep-going.json` and stand down when armed |

### Command

`/loopbreaker` (status), `/loopbreaker on`, `/loopbreaker off` — per-session
arm/disarm in the state file, same shape as `/keepgoing`.

## Tests (`tests/test_loop_breaker.py`)

Pattern: afk-delegation's tests — pure logic imported directly, `__init__.py` loaded
as a synthetic package against a fake `ctx`. Run `python3 -m pytest tests/ -q` from
the plugin folder.

Pure logic:
- `loop_signature`: the Dec 31 incident text (repeated short lines) → True; the
  2k-char window-repeat case → True; legitimate repetition (table rows with varying
  content, code with repeated tokens, "say X 50 times" style output) → False.
- `decide_steer`: every row of the decision table, including deference and caps.
- `steering_message`: contains no looped text; mentions the tool-call-now instruction.

Wiring (fake ctx):
- `on_session_end(failed=True, turn_exit_reason="truncated")` with a confirmed
  watcher → one `inject_message` with the steer, after the delay (fake timer).
- `interrupted=True` → no injection. keep-going armed → no injection. Cap reached →
  no injection, state `gave up`. `inject_message` returns False → counted, no storm.
- Successful turn resets the counter.

## Milestones

1. **M1 — pure logic + tests.** `loopbreaker.py` + `tests/test_loop_breaker.py`,
   green. No Hermes imports.
2. **M2 — wiring + fake-ctx tests.** `__init__.py`: hooks, state file, command,
   timer injection. All wiring tests green.
3. **M3 — install + smoke.** Copy the folder to `~/.hermes/profiles/code/plugins/
   loop-breaker`, add the config entry (`allow_gateway_injection: true`), restart
   the profile. Smoke: `/loopbreaker status` answers; confirm `on_session_end` fires
   on the local gateway platform (keep-going's armed state suggests yes — verify
   with a live turn); watch for a real repetition event and check the steer fires.
4. **M4 — future, separate decisions.** Layer 2 early intervention (needs the
   gateway mid-turn injection experiment) and Layer 3 penalties (needs the oMLX
   curl from DOABILITY.md). Not part of v1.

## Verification checklist

Verified in source (this machine, 1.0.6):
- Repetition cut → `turn_exit_reason="truncated"`, `failed=True`, partial discarded,
  loop text never replayed.
- `on_session_end` kwargs shape; `on_stream_delta` payload shape; observer-only
  stream hooks; `llm_request` middleware exists (future); `inject_message` paths
  (CLI interrupt queue / pending input; gateway keyless injector).
- keep-going precedent: post-turn injection works on this setup with
  `allow_gateway_injection: true`.
- The Dec 31 incidents and the manual "make the call and finish pls" (agent.log).

To confirm live (M3):
- `on_session_end` firing on the local gateway platform for a repetition cut.
- Exact `post_tool_call` kwarg names for turn keying.
- First real steer: message accepted, model retries, no double-nudge with keep-going.

Untested (carried from the study, not blocking v1):
- oMLX acceptance of `frequency_penalty`/`presence_penalty` (Layer 3 only).
- Gateway mid-turn injection semantics (Layer 2 intervention only).
