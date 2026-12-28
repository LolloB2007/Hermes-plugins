# fromzero

Smart compaction for Hermes Agent: the compaction message is **built from zero**.

Instead of Hermes' built-in template (fixed `historical_task` / `goal` /
`constraints` / `resolved_questions` sections, incrementally updated on each
compaction), `fromzero` synthesizes a fresh handoff from the full raw
transcript every time:

- **No template.** The summarizer writes the handoff in whatever structure
  fits the conversation. A coverage checklist names what must survive
  (current task + next steps, decisions, files, errors + fixes, constraints,
  test status, open questions) — the model chooses the order and shape.
- **Current file state only.** The handoff describes what each file *is now*.
  It never narrates a file's change history or multiple stages of the same
  file. When history matters, the handoff says: `history: check git diff -- <path>`.
- **Fresh every compaction.** The engine keeps its own raw transcript copy
  per session and re-summarizes the whole thing each time. The previous
  summary is discarded, never chained.
- **Over-window batching.** Transcripts larger than the summarizer's input
  budget are split into chronological segments, each summarized, then merged
  by a reduce pass where the latest state per file wins.
- **Local model swap.** When the summarizer runs on the same oMLX server as
  the harness's working model (one model in memory at a time), the engine
  unloads the working model, loads the summarizer (with its DFlash
  speculative-decoding drafter), compacts, then restores the working model.
  Serialized by a shared lock; restoration happens in a `finally` block.
- **Fail-safe.** Any failure returns the message list unchanged — the host
  keeps the old history and shows its normal warning.

## Activation

The engine is a context-engine plugin. It is never auto-activated; set it
explicitly:

```yaml
# config.yaml
context:
  engine: "fromzero"
```

or:

```
hermes config set context.engine fromzero
```

Revert with `hermes config set context.engine compressor`.

## Settings

All under `plugins.entries.fromzero.settings` in `config.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `omlx_base_url` | `http://127.0.0.1:9140` | oMLX server |
| `omlx_api_key_cmd` | — | shell command printing the oMLX API key (e.g. a `plutil -extract` one-liner) |
| `omlx_api_key` | — | direct API key (alternative to the cmd) |
| `summarizer_model` | `Qwen3.5-9B-oQ6e-mtp` | model that writes the handoff |
| `summarizer_context_tokens` | `262144` | summarizer's context window |
| `summarizer_output_reserve_tokens` | `32768` | reserved for the handoff output |
| `summarizer_safety_tokens` | `8192` | extra safety margin |
| `summarizer_max_tokens` | `16384` | max output tokens per summarizer call |
| `summarizer_timeout_seconds` | `900` | per-call HTTP timeout |
| `tail_messages` | `8` | recent messages kept verbatim after compaction |
| `manage_model_swap` | `true` | unload/load models around the compaction call |

Example:

```yaml
plugins:
  entries:
    fromzero:
      settings:
        omlx_api_key_cmd: "/usr/bin/plutil -extract auth.api_key raw -o - ~/.omlx/settings.json"
        summarizer_model: "Qwen3.5-9B-oQ6e-mtp"
        summarizer_context_tokens: 262144
```

The input budget per summarizer call is
`summarizer_context_tokens - summarizer_output_reserve_tokens -
summarizer_safety_tokens` (221,184 tokens with the defaults).

## How a compaction runs

1. The engine updates its per-session raw transcript (the host only passes
   the already-compacted list; the engine appends everything after the
   previous summary message to its raw copy).
2. It renders the raw transcript as `[USER]/[ASSISTANT]/[TOOL_CALL]/
   [TOOL_RESULT]` lines, clipping old tool payloads (the newest 10 tool
   exchanges keep 4x detail so current file state stays visible).
3. Under the swap lock: ensure the summarizer model is loaded (evicting the
   working model if it shares the server), then one summarizer call — or
   batch + merge when over budget.
4. Restore: unload the summarizer, reload the working model.
5. Assemble: `[system prompt] + [handoff user message] + [sanitized tail]`.
   The handoff carries the host's `SUMMARY_PREFIX` framing (so the session
   layer recognizes it and the next model treats it as reference-only) and
   the `_compressed_summary` metadata key. The tail is sanitized against
   orphaned tool calls/results so the wire format stays valid.

## Limitations (v1)

- Raw transcript history is **in-memory per session**. After a gateway
  restart the engine re-baselines from the compacted history it can see
  (logged as a warning); pre-compaction raw detail is not re-summarized
  until the next full session.
- The summarizer call bypasses `services.llm` (direct oMLX HTTP) so the
  model, window, and endpoint live in one config block. Host-side audit
  logging does not see these calls; oMLX's own logs do.
- `SUMMARY_PREFIX` is copied from `session_rules.turns` (Hermes v1.1.1);
  the host does not expose it to SDK plugins. Re-check it after Hermes
  upgrades.
- Model-swap timing: each compaction pays one unload + load cycle for the
  summarizer and one load for the restored working model (oMLX estimates
  ~1s/GB).

## Files

- `__init__.py` — SDK wiring: `plugin.provider(engine)` + setup
- `engine.py` — `FromZeroEngine(ContextEngine)`: raw history, batching,
  swap orchestration, tail sanitization
- `synthesis.py` — prompts, transcript rendering, batching (pure functions)
- `omlx.py` — oMLX HTTP client: status/load/unload/completions, swap helpers
