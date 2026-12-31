# Hermes plugins

Just a bunch of random Hermes Agent plugins I use.

Each plugin lives in its own folder. Short version of what each one does and how it works:

## fromzero

Smart compaction for Hermes Agent: the compaction message is built **from zero**.

Instead of Hermes' built-in template (fixed sections, updated incrementally on every compaction), `fromzero` synthesizes a fresh handoff from the full raw transcript each time:

- **No template.** The summarizer writes the handoff in whatever structure fits the conversation; a coverage checklist names what must survive (current task + next steps, decisions, files, errors + fixes, constraints, test status, open questions).
- **Current file state only.** The handoff describes what each file *is now*. When history matters, it says: `history: check git diff -- <path>`.
- **Fresh every compaction.** The engine keeps its own raw transcript copy per session and re-summarizes the whole thing; the previous summary is discarded, never chained.
- **Over-window batching.** Transcripts larger than the summarizer's input budget are split into chronological segments, summarized, then merged by a reduce pass where the latest state per file wins.
- **Local model swap.** When the summarizer runs on the same oMLX server as the working model (one model in memory at a time), the engine unloads the working model, loads the summarizer, compacts, then restores it — serialized by a shared lock.
- **Fail-safe.** Any failure returns the message list unchanged; the host keeps the old history.

Activation: set `context.engine: fromzero` in `config.yaml` (or `hermes config set context.engine fromzero`). Settings live under `plugins.entries.fromzero.settings`. Full details in [`fromzero/README.md`](fromzero/README.md).

## afk-delegation

Never ask, decide, and report at the end — for when Lorenzo is away.

With AFK on (`/afk`), a `clarify` call is never shown: the plugin blocks it, answers with the **recommended decision** (the first option the model would have listed), records it, and tells the model to keep working. The model ends its reply with an **"AFK decisions"** section listing every decision it made, so nothing is lost to silence.

- **Wired into the harness.** Same conversation keying as hermes-harness: a subagent shares its parent's state, a compaction keeps the conversation (the standing note is re-sent after one). `/afk` sits beside `/mode` and `/role`.
- **Hard block, not a rewrite.** `pre_tool_call` blocks `clarify` and returns the decision as the tool result; an open question with no choices tells the model to take the safest reversible option and say which.
- **Reminder until reported.** `pre_llm_call` injects the standing note once per conversation and reminds the model of unreported decisions each turn; `post_llm_call` sees the "AFK decisions" section and stops the reminder.
- **Safety kept.** It does not bypass the approval gate for dangerous commands — AFK is about questions and decisions, not waving through destructive actions.

Activation: `/afk` toggles it for the conversation (`/afk on|off|status`). Set `plugins.entries.afk-delegation.settings.default_on: true` for a profile that runs unattended. Full details in [`afk-delegation/README.md`](afk-delegation/README.md).

## loop-breaker

When a turn dies on a repetition cut, the model retries on its own — no manual resend.

Hermes detects repetition loops mid-stream and cuts them, but the turn then dies and the user has to resend by hand. `loop-breaker` injects a tailored steer after the cut ("the reply degenerated and was discarded — don't narrate, make the tool call now") and lets the model retry.

- **Trigger.** `on_session_end` with `failed=True` + `turn_exit_reason="truncated"` (the repetition cut's stamp), disambiguated by an observe-only `on_stream_delta` watcher (the Dec 31 loop shape: cycling short lines) or the zero-tool fallback.
- **Safety.** Max 2 steers per session then it gives up; never on a user interrupt; injection refusals count toward the cap; the looped text is never in the retry's context (the host discards it), so a steer cannot re-seed the loop.
- **Defers to keep-going.** When keep-going is armed for the session, its FAILED nudge covers the turn with plan context — loop-breaker stands down.
- **On by default** — it's a safety net, and it works in bare sessions with no plan armed. `/loopbreaker on|off|status` per session.

Activation: installed and enabled for the `code` profile (`plugins.entries.loop-breaker.allow_gateway_injection: true`); takes effect on the next Hermes restart. Doability study: [`loop-breaker/DOABILITY.md`](loop-breaker/DOABILITY.md); implementation plan: [`loop-breaker/PLAN.md`](loop-breaker/PLAN.md).

## To be built

Plugins Lorenzo asked for that do not exist yet:

- **vault-sync-monitor** — prevents a session from ending until the vault is updated: before the final reply it checks that everything worth keeping reached the vault through `vaultctl` (always `--as Hermes`, briefing with `vaultctl brief --as Hermes` first), and nudges the model to write what is missing.
