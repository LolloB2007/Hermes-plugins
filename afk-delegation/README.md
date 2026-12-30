# afk-delegation

When Lorenzo is away, the model never asks — it decides, records, and reports.

With AFK delegation **on**, a `clarify` call is never shown to Lorenzo. The plugin blocks it,
answers it with the **recommended decision** (the first option the model would have listed),
records the decision, and tells the model to keep working. At the end of the reply the model
lists every decision it made in an **"AFK decisions"** section, so nothing is lost to silence.

## How it works

- **`/afk`** toggles it for the conversation (no word = toggle; `/afk on`, `/afk off`,
  `/afk status`). It sits beside the hermes-harness `/mode` and `/role` and uses the same
  conversation keying: a subagent shares its parent's state, and a compaction keeps the
  conversation (the standing note is re-sent after one).
- **`pre_tool_call` on `clarify`** — while AFK is on, the call is blocked. The block message
  carries the decision made for the model (`question → first choice`) and the order not to ask
  again. An open question with no choices tells the model to take the safest reversible option
  and say which.
- **`pre_llm_call`** — injects the standing note ("AFK delegation is ON… never ask… end your
  reply with an 'AFK decisions' section") once per conversation, and re-sends it after a
  compaction. While decisions are unreported it also reminds the model of them each turn.
- **`post_llm_call`** — a reply that contains the "AFK decisions" section has reported
  everything pending, so the reminder stops.
- Decisions live in the plugin's own state file, pruned to the last 60 conversations.

## What it does **not** do

- It does **not** bypass the approval gate for dangerous commands. Approvals are a separate
  safety mechanism; AFK is about questions and decisions, not about waving through destructive
  actions. Lorenzo still gets asked before anything destructive.
- It does not stop the model from asking in plain reply text by rewriting the reply — the
  standing note instructs it not to, and the `clarify` tool is hard-blocked, but a model that
  ignores the note and asks in prose is not rewritten.

## Settings

Under `plugins.entries.afk-delegation.settings`:

- `default_on` (bool, default `false`) — a conversation that never ran `/afk` starts AFK when
  this is true. Useful for a profile that runs unattended overnight.

## Tests

```sh
cd afk-delegation && python3 -m pytest tests/ -q
```

18 tests: the pure decision logic (`afk.py`) and the hook wiring against a fake `ctx`.