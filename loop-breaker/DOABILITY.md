# Doability study: a plugin that steers the model when it loops

Date: 2027-01-01 · Hermes Agent 1.0.6 (source inspected at
`/Applications/Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent`)

## Verdict

**Doable — yes, with one honest caveat.** The host already detects repetition loops
mid-stream and cuts them; what is missing is the *recovery*: today the turn dies and
Lorenzo has to type "make the call and finish pls" by hand (he did, at 21:53 on
Dec 31, nine minutes after the second cut). A plugin can automate exactly that:
detect the loop, inject a steering message, let the model retry on its own.

Three layers are buildable, in increasing order of ambition:

| Layer | What it does | Effort | Confidence |
|---|---|---|---|
| 1. Auto-recovery steering | After the host's cut, inject a tailored steer and retry automatically | ~1 day | High — keep-going proves the plumbing |
| 2. Early detection | Watch stream deltas, act *before* the host's 16k-char threshold | +2–3 days | Medium — can't stop the stream, only hard-interrupt; false-positive risk |
| 3. Sampling countermeasures | Inject `frequency_penalty`/`presence_penalty` via `llm_request` middleware | +0.5–1 day | Medium — server support untested |

True *mid-stream* steering (appending context to an in-flight request) is **not**
doable with the current plugin API. Details below.

## What happens today (verified in source)

The host has a real repetition guard, not a stub:

- `agent/repetition_guard.py` — `is_repetition_dominated()`: a fragment of 400+ chars
  where 60-char windows cover ≥50% of it trips three detectors (line-repeat, window-count,
  periodic-run). `is_runaway_repetition()` adds a distinct-line-ratio check (≤50% distinct
  lines) so legitimately repetitive output (table rows, batch SQL) survives.
- `RunawayStreamWatch` (same file) — applies the stricter criterion *while streaming*,
  per channel (visible text and reasoning). First check at 16,000 chars, then the gap
  doubles up to a 64k-char tail window. Work stays linear in output size.
- `agent/chat_completion_helpers.py:3160` — on detection the stream is closed,
  `finish_reason` is forced to `"length"`, and `response._runaway_repetition = True`.
  Log line: `Stream cut: the {channel} turned into a runaway repetition loop`.
- `agent/turn_truncation.py:481-486` — `_runaway_repetition` ends the turn immediately
  ("Response Stopped — Repetition Detected"), the partial is **discarded**, and the
  looped text is deliberately never replayed (re-seeding the loop on the next request
  is a known failure, #112764). Result: `completed=False`, `failed=True`,
  `failure_reason="truncated"`, `failure_retryable=True`.
- Stop path: a *completed* answer of 16k+ chars that is repetition-dominated is also
  cut (`agent/turn_final_response.py:358`).

**His actual incidents** (`~/.hermes/profiles/code/logs/agent.log`):

```
2026-12-31 21:16:08  Stream cut: the reasoning turned into a runaway repetition loop
                     (model=Qwen4-35B-A3B-oQ3h-bf16-ngram-mtp, provider=custom)
                     API call #89, latency 205.8s          ← the screenshot's "Thought for 205s"
2026-12-31 21:24:37  Stream cut: the reasoning turned into a runaway repetition loop
                     API call #1, latency 357.6s, ttft 147.7s
2026-12-31 21:53:09  inbound message: msg_len=28  ← "make the call and finish pls"
```

Both loops were in the **reasoning channel** of the local Qwen model via oMLX
(`127.0.0.1:9140`). The visible shape in the screenshot ("Now." / "Outputting." /
"OK." / "Let me emit.") is the announce-but-never-act loop: the model keeps saying it
will make a tool call and never emits one. Note the second cut burned 357s, of which
147s was time-to-first-token — the model was already degenerate before emitting.

The manual message at 21:53 is precisely what a plugin should send automatically.

## What the plugin API gives us (verified)

From `hermes_cli/plugins.py` (`VALID_HOOKS`), `hermes_cli/plugins_context.py`,
`agent/plugin_stream_hooks.py`, `agent/stream_delivery.py`, `hermes_cli/plugins_injection.py`:

1. **Stream observers** — `on_stream_start` / `on_stream_delta` / `on_stream_end` /
   `on_interim_message`. Async: each callback gets its own bounded queue (1024,
   drop-oldest) and daemon worker thread, off the token path. Payload is immutable:
   `turn_id`, `iteration`, `session_id`, `model`, `provider`, `surface`, `delta`,
   `kind` (`text` | `reasoning`). **Observers cannot transform or stop the stream.**
   Reasoning deltas are opt-in: `plugins.stream_reasoning_deltas: true` (default off) —
   relevant because his loops are in the reasoning channel.
2. **Turn-end hook** — `on_session_end` fires per turn with `completed`, `failed`,
   `interrupted`, `conversation_id`, `turn_exit_reason` (= `failure_reason`, so
   `"truncated"` for a repetition cut), plus provider-failure fields
   (`agent/turn_observer_lifecycle.py:27-43`).
3. **`ctx.inject_message(content)`** — the steering primitive:
   - CLI direct mode: while the agent runs, the message lands in `_interrupt_queue`;
     the monitor thread calls `agent.interrupt(msg)` — the current turn is hard-stopped
     and the message becomes the next prompt (`hermes_cli/cli_chat_turn_mixin.py:671`).
     With no agent running it becomes `_pending_input` (next turn).
   - Gateway mode (his setup): needs `session_key` or `origin` plus
     `plugins.entries.<id>.allow_gateway_injection: true` — keep-going already has this
     (`config.yaml:127`) and works.
   - Returns `bool`: accepted or refused. Plugins must handle refusal.
4. **`llm_request` middleware** — `ctx.register_middleware("llm_request", cb)`;
   `{"request": {...}}` **replaces the provider kwargs** (`hermes_cli/middleware.py`,
   applied at `agent/turn_api_request.py:186`). Hermes itself sets no repetition
   penalties anywhere in `agent/` (grep: zero hits for `frequency_penalty`,
   `presence_penalty`, `repetition_penalty`).
5. **`pre_llm_call`** — can inject context notes (afk-delegation's pattern).
6. `pre_api_request` is observer-only (return value ignored). `hold_stream` applies
   only to `transform_llm_output` (holds the stream for a rewrite; cannot stop it).

**Precedent:** keep-going already does post-turn injection on failed turns, with
copy that targets exactly this failure mode: *"Don't announce the next step, make
the tool call now."* It is armed per-session and nudges until the plan is done.
The new plugin is the always-on, repetition-specific version of that.

## Layer 1 — auto-recovery steering (~1 day, high confidence)

The turn ends on a repetition cut; `on_session_end` fires with `failed=True` and
`turn_exit_reason="truncated"`. The plugin injects a steering message and the model
retries on its own. No manual resend.

- **Signal:** `failed=True` + `turn_exit_reason="truncated"` is ambiguous (other
  truncation paths stamp the same reason), so the plugin disambiguates with its own
  `on_stream_delta` watcher (Layer 2's detector, run in observe-only mode) or, more
  cheaply, treats `truncated` + no tool calls in the turn as the repetition shape.
  Either way the host's cut is the hard guarantee; the plugin only decides *whether*
  and *how* to steer.
- **Steering message** (draft): the reply degenerated into a repetition loop and was
  cut; the looped text was discarded — do not re-emit it; state what the task was
  (from the armed plan, if any); *make the tool call now instead of narrating it*;
  if genuinely blocked, write the next step into the plan file and stop.
- **Safety:** the looped partial is never in the retry's context (verified: the
  stream-cut path discards it and appends nothing), so the steer cannot re-seed the
  loop. Cap auto-retries per session (2), back off between them, never fire on a
  user interrupt (`interrupted=True`), and stand down if the user is typing.
- **Coordination:** defer to keep-going when it is armed for the session (it already
  nudges on failed turns) — otherwise both would inject.
- **Config:** `allow_gateway_injection: true` like keep-going; handle `inject_message`
  returning `False` (log, don't retry-storm).

What the user sees: the cut notice, then — without typing anything — the model
retrying with a steer. That is the whole pain point of the screenshot, removed.

## Layer 2 — early detection (+2–3 days, medium confidence)

Run a cheaper detector on `on_stream_delta` and act before the host's 16k-char
threshold — his second cut wasted 357s; an earlier cut could waste ~30s.

- **Detector:** high-confidence signatures only — e.g. the same short line emitted
  ≥5 times consecutively, or ~2k chars with near-total n-gram repetition. The host's
  thresholds are conservative *on purpose* (legitimate repetitive output exists);
  an earlier detector is necessarily less certain, so false positives must be
  near-impossible or the plugin kills good turns.
- **Action:** stream hooks cannot stop the stream. The only mid-turn primitive is
  `inject_message` → in CLI direct mode that triggers `agent.interrupt()` — a hard
  stop plus steer, i.e. "early cut + steer". In gateway mode the mid-turn injection
  semantics (interrupt now vs. queue until turn end) are **untested** — keep-going
  only ever injects after the turn ends. This needs an experiment before committing.
- **Reasoning channel:** his loops are reasoning-channel; plugin visibility there
  requires `plugins.stream_reasoning_deltas: true`. The host's own watch runs
  regardless, so Layer 1 works without this config; Layer 2 on reasoning needs it.

## Layer 3 — sampling countermeasures (+0.5–1 day, medium confidence)

Prevention instead of recovery: an `llm_request` middleware injects
`frequency_penalty` / `presence_penalty` (0.3–0.5) into the request kwargs.

- Verified: the middleware can replace the payload, and Hermes sends no penalties
  today. The OpenAI-compatible chat-completions spec includes both parameters and
  llama.cpp-style servers accept them — but **oMLX's acceptance is untested**: my
  probe was blocked by auth (401 on a dummy key; the real key lives in a secret file
  I don't touch). One curl settles it:

  ```
  curl -s http://127.0.0.1:9140/v1/chat/completions \
    -H "Authorization: Bearer ***" -H "Content-Type: application/json" \
    -d '{"model":"...","messages":[{"role":"user","content":"hi"}],
         "max_tokens":5,"frequency_penalty":0.5,"presence_penalty":0.3}'
  ```

  A 200 means supported; a 400 on the parameter means the server ignores/rejects it.
- **Risk:** penalties degrade quality on legitimately repetitive content (code with
  repeated tokens, templated output). Make it conditional: per-model config, or
  armed per-session after the first loop — never globally by default.
- Complements Layers 1–2: fewer loops in the first place.

## Not doable with the current API

- **True mid-stream steering.** The `/steer` mechanism (`agent._pending_steer`,
  drained at "before_request"/"after_tools" stages) has no plugin-facing surface;
  stream hooks are immutable observers; `pre_api_request` cannot modify. The only
  mid-turn lever is the hard interrupt above.
- **Automatic model switching** after repeated loops (the cut notice's `/model`
  advice). `ctx.models` (HostModels) is a read-only row listing; there is no
  plugin API to switch the session's model.
- **Stream rewriting/stopping.** `transform_llm_output` + `hold_stream` rewrite the
  *final* output; nothing in the plugin surface can cut a live stream.

## Open questions

1. Gateway mid-turn injection semantics (interrupt vs. queue) — experiment needed
   for Layer 2. (Layer 1 only injects post-turn, where keep-going already proves it.)
2. oMLX penalty-parameter support — one curl (above).
3. Does `on_session_end` fire identically on the local gateway platform for every
   failure shape? keep-going's armed state suggests yes; confirm with a live test.
4. Naming: `loop-breaker` here is a placeholder.

## Recommendation

Build **Layer 1** first: it removes the actual pain (manual resend) with plumbing
that already exists and is proven on this machine, in about a day. Add Layer 2's
detector as the disambiguator for Layer 1 anyway (observe-only), and promote it to
early intervention only after the gateway-injection experiment. Layer 3 as a config
flag once the curl says oMLX accepts penalties. Score: the idea is a 9/10 — the
host does the hard detection work already; the plugin is the missing recovery loop.
The only points it can lose are Layer 2's false-positive risk and the untested
gateway mid-turn path.
