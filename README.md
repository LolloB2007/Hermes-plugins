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

## To be built

Plugins Lorenzo asked for that do not exist yet:

- **afk-delegation** — when active, the model never asks questions: it sticks to the recommended decision (the first option it would have listed), keeps working without interrupting, and reports every decision it made at the end of its reply instead. Wired into the hermes-harness conversation model (same session/compaction/subagent keying, `/afk` beside `/mode` and `/role`).
- **vault-sync-monitor** — prevents a session from ending until the vault is updated: before the final reply it checks that everything worth keeping reached the vault through `vaultctl` (always `--as Hermes`, briefing with `vaultctl brief --as Hermes` first), and nudges the model to write what is missing.
