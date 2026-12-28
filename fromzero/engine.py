"""FromZero context engine — the compaction message is built from zero.

Design (agreed with the plugin owner):
  * Free-form synthesis: the summarizer writes the whole handoff fresh; a
    coverage checklist (not a section template) names what must survive.
  * File state rule: only the CURRENT state of each file is carried forward;
    change history is delegated to ``git diff``.
  * Fresh every time: the engine keeps its own raw transcript copy per
    session and re-synthesizes from the full raw history on every
    compaction; the previous summary is discarded, never chained.
  * Over-window transcripts are batched: segments are summarized, then a
    reduce pass merges them (latest state per file wins).
  * Local model swap: when the summarizer runs on the same oMLX server as
    the harness's working model, the engine unloads the working model,
    loads the summarizer, compacts, then restores the working model.
  * Fail-safe: any failure returns the message list unchanged; the host
    keeps the old history and surfaces the warning.
"""

from __future__ import annotations

import copy
import logging
import threading
from typing import Any, Optional

from hermes_sdk.context import ContextEngine

from . import synthesis
from .omlx import OmlxClient, OmlxError

logger = logging.getLogger("fromzero")

# Session-layer recognition keys (mirror session_rules.turns; the host does
# not expose them to SDK plugins).
COMPRESSED_SUMMARY_METADATA_KEY = "_compressed_summary"
COMPRESSED_SUMMARY_HAS_USER_TURN_KEY = "***"

COMPACTION_MARKER = "[CONTEXT COMPACTION"

DEFAULTS: dict[str, Any] = {
    "omlx_base_url": "http://127.0.0.1:9140",
    "summarizer_model": "Qwen3.5-9B-oQ6e-mtp",
    "summarizer_context_tokens": 262144,
    "summarizer_output_reserve_tokens": 32768,
    "summarizer_safety_tokens": 8192,
    "summarizer_max_tokens": 16384,
    "summarizer_timeout_seconds": 900.0,
    "tail_messages": 8,
    "manage_model_swap": True,
}


class _Settings:
    """Plugin settings (plugins.entries.fromzero.settings) with defaults."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.omlx_base_url = str(raw.get("omlx_base_url") or DEFAULTS["omlx_base_url"])
        self.omlx_api_key_cmd: str | None = raw.get("omlx_api_key_cmd") or None
        self.omlx_api_key: str | None = raw.get("omlx_api_key") or None
        self.summarizer_model = str(raw.get("summarizer_model") or DEFAULTS["summarizer_model"])
        self.summarizer_context_tokens = int(
            raw.get("summarizer_context_tokens") or DEFAULTS["summarizer_context_tokens"])
        self.summarizer_output_reserve_tokens = int(
            raw.get("summarizer_output_reserve_tokens") or DEFAULTS["summarizer_output_reserve_tokens"])
        self.summarizer_safety_tokens = int(
            raw.get("summarizer_safety_tokens") or DEFAULTS["summarizer_safety_tokens"])
        self.summarizer_max_tokens = int(
            raw.get("summarizer_max_tokens") or DEFAULTS["summarizer_max_tokens"])
        self.summarizer_timeout_seconds = float(
            raw.get("summarizer_timeout_seconds") or DEFAULTS["summarizer_timeout_seconds"])
        self.tail_messages = int(raw.get("tail_messages") or DEFAULTS["tail_messages"])
        self.manage_model_swap = bool(
            raw.get("manage_model_swap", DEFAULTS["manage_model_swap"]))

    @property
    def input_budget(self) -> int:
        """Transcript tokens that fit in the summarizer window per call."""
        return max(
            1024,
            self.summarizer_context_tokens
            - self.summarizer_output_reserve_tokens
            - self.summarizer_safety_tokens,
        )


class FromZeroEngine(ContextEngine):
    """Context engine that synthesizes each compaction message from zero."""

    def __init__(self) -> None:
        # Token state the host reads directly (ContextEngine ABC contract).
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.threshold_tokens = 0
        self.context_length = 0
        self.compression_count = 0
        self.threshold_percent = 0.75
        # Wiring (set once at activation; shared with clones).
        self._services: Any = None
        self._settings: _Settings | None = None
        self._omlx: OmlxClient | None = None
        # Per-session raw transcripts, shared across agent clones so a
        # session's "fresh from zero" history survives clone_for_agent().
        self._raw_histories: dict[str, list[dict[str, Any]]] = {}
        self._swap_lock = threading.Lock()
        self._session_id: str | None = None
        self._main_model: str | None = None

    # --- identity -------------------------------------------------------------

    @property
    def name(self) -> str:
        return "fromzero"

    # --- activation -------------------------------------------------------------

    def configure(self, services: Any) -> None:
        """Wire profile services at plugin activation (idempotent)."""
        self._services = services
        raw: dict[str, Any] = {}
        try:
            for key, default in DEFAULTS.items():
                value = services.settings.get(key, default)
                raw[key] = default if value is None else value
            for optional_key in ("omlx_api_key_cmd", "omlx_api_key"):
                value = services.settings.get(optional_key)
                if value:
                    raw[optional_key] = value
        except Exception as exc:  # settings unavailable: defaults still work
            logger.warning("fromzero: settings read failed (%s); using defaults", exc)
        self._settings = _Settings(raw)
        self._omlx = OmlxClient(
            self._settings.omlx_base_url,
            api_key_cmd=self._settings.omlx_api_key_cmd,
            api_key=self._settings.omlx_api_key,
            timeout=self._settings.summarizer_timeout_seconds,
        )
        logger.info(
            "fromzero: configured (summarizer=%s window=%d budget=%d tail=%d swap=%s)",
            self._settings.summarizer_model,
            self._settings.summarizer_context_tokens,
            self._settings.input_budget,
            self._settings.tail_messages,
            self._settings.manage_model_swap,
        )

    # --- ABC contract -------------------------------------------------------------

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens") or 0)
        self.last_total_tokens = int(usage.get("total_tokens") or 0)

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        if tokens <= 0 or self.threshold_tokens <= 0:
            return False  # unknown window: never fire blind
        return tokens >= self.threshold_tokens

    def update_model(
        self, model: str, context_length: int, base_url: str = "", api_key: str = "",
        provider: str = "", api_mode: str = "",
    ) -> None:
        super().update_model(model, context_length, base_url, api_key, provider, api_mode)
        self._main_model = model

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        self._session_id = str(session_id)

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        self._raw_histories.pop(str(session_id), None)
        if self._session_id == str(session_id):
            self._session_id = None

    def on_session_reset(self) -> None:
        super().on_session_reset()
        if self._session_id:
            self._raw_histories.pop(self._session_id, None)
        self._session_id = None

    def clone_for_agent(self) -> "FromZeroEngine":
        """Per-agent clone sharing services, raw histories and the swap lock."""
        clone = FromZeroEngine()
        clone._services = self._services
        clone._settings = self._settings
        clone._omlx = self._omlx
        clone._raw_histories = self._raw_histories
        clone._swap_lock = self._swap_lock
        clone.context_length = self.context_length
        clone.threshold_tokens = self.threshold_tokens
        clone.threshold_percent = self.threshold_percent
        clone._base_threshold_percent = getattr(
            self, "_base_threshold_percent", self.threshold_percent)
        return clone

    def prune_tool_results_only(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None,
        *, cold_cache: bool = False, turn_start: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deterministically clip old tool results (no LLM call)."""
        out: list[dict[str, Any]] = []
        pruned = 0
        count = len(messages)
        cutoff = turn_start if turn_start is not None else count - 2
        for index, message in enumerate(messages):
            content = message.get("content")
            if (
                message.get("role") == "tool"
                and index < cutoff
                and isinstance(content, str)
                and len(content) > 8000
            ):
                clipped = dict(message)
                clipped["content"] = (
                    content[:2000]
                    + f"\n[... fromzero pruned {len(content) - 2000} chars of old tool result ...]"
                )
                out.append(clipped)
                pruned += 1
            else:
                out.append(message)
        return out, pruned

    # --- compaction -------------------------------------------------------------

    def compress(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None,
        focus_topic: str | None = None, force: bool = False, memory_context: str = "",
    ) -> list[dict[str, Any]]:
        """Compact ``messages`` into a from-zero handoff (fail-safe no-op)."""
        try:
            return self._compress(messages, focus_topic, memory_context)
        except Exception as exc:
            logger.warning(
                "fromzero: compaction failed (%s: %s); history kept unchanged",
                type(exc).__name__, exc,
            )
            return messages

    def _compress(
        self, messages: list[dict[str, Any]], focus_topic: str | None, memory_context: str,
    ) -> list[dict[str, Any]]:
        if not self._settings or not self._omlx:
            logger.warning("fromzero: compress() before configure(); history kept unchanged")
            return messages

        session_id = self._session_id or "__default__"
        raw = self._update_raw_history(session_id, messages)
        if not raw:
            return messages

        non_system = [m for m in messages if m.get("role") != "system"]
        candidates = [m for m in non_system if not self._is_summary(m)]
        tail = candidates[-self._settings.tail_messages:]

        raw_text = synthesis.render_transcript(raw)
        has_user_turn = any(m.get("role") == "user" for m in raw)
        raw_tokens = synthesis.estimate_tokens(raw_text)
        tail_tokens = synthesis.estimate_tokens(synthesis.render_transcript(tail))
        if raw_tokens <= tail_tokens:
            return messages  # everything already fits verbatim in the tail

        budget = self._settings.input_budget
        with self._swap_lock:
            unloaded_main = False
            try:
                if self._settings.manage_model_swap:
                    unloaded_main = self._omlx.ensure_summarizer(
                        self._settings.summarizer_model, self._main_model)
                if raw_tokens <= budget:
                    summary_text = self._synthesize(
                        raw_text, focus_topic, memory_context, has_user_turn, segment=None)
                else:
                    batches = synthesis.split_batches(raw_text, budget)
                    logger.info(
                        "fromzero: transcript ~%d tokens > budget %d; batching into %d segments",
                        raw_tokens, budget, len(batches),
                    )
                    parts = [
                        self._synthesize(
                            batch, focus_topic, memory_context, has_user_turn,
                            segment=(index + 1, len(batches)),
                        )
                        for index, batch in enumerate(batches)
                    ]
                    summary_text = self._merge(parts, focus_topic, memory_context)
            finally:
                if self._settings.manage_model_swap:
                    self._omlx.restore_main(
                        self._settings.summarizer_model, self._main_model, unloaded_main)

        summary_text = (summary_text or "").strip()
        if not summary_text:
            raise OmlxError("summarizer returned an empty handoff")

        result = self._assemble(messages, summary_text, has_user_turn)
        self.compression_count += 1
        self.last_prompt_tokens = synthesis.estimate_tokens(
            synthesis.render_transcript([m for m in result if m.get("role") != "system"]))
        logger.info(
            "fromzero: compaction #%d done (raw=%d msgs, handoff~%d tokens, tail=%d msgs)",
            self.compression_count, len(raw), self.last_prompt_tokens, len(result) - 1,
        )
        return result

    # --- raw history (fresh-from-zero state) ------------------------------------

    def _update_raw_history(
        self, session_id: str, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Keep the full raw transcript per session across compactions."""
        non_system = [m for m in messages if m.get("role") != "system"]
        stored = self._raw_histories.get(session_id)
        if stored is None:
            stored = copy.deepcopy(non_system)
            self._raw_histories[session_id] = stored
            return stored
        index = self._find_summary_index(non_system)
        if index is None:
            logger.warning(
                "fromzero: no previous compaction message found in session %s; "
                "re-baselining raw history (pre-compaction detail will not be "
                "re-summarized)", session_id,
            )
            stored = copy.deepcopy([m for m in non_system if not self._is_summary(m)])
            self._raw_histories[session_id] = stored
            return stored
        fresh = [
            copy.deepcopy(m) for m in non_system[index + 1:] if not self._is_summary(m)
        ]
        stored.extend(fresh)
        return stored

    def _is_summary(self, message: dict[str, Any]) -> bool:
        if message.get(COMPRESSED_SUMMARY_METADATA_KEY):
            return True
        if message.get("role") != "user":
            return False
        return synthesis.content_text(message.get("content")).lstrip().startswith(
            COMPACTION_MARKER)

    def _find_summary_index(self, messages: list[dict[str, Any]]) -> int | None:
        for index in range(len(messages) - 1, -1, -1):
            if self._is_summary(messages[index]):
                return index
        return None

    # --- summarizer calls ---------------------------------------------------------

    def _synthesize(
        self, transcript_text: str, focus_topic: str | None, memory_context: str,
        has_user_turn: bool, segment: tuple[int, int] | None,
    ) -> str:
        system = synthesis.build_system_prompt(
            focus_topic=focus_topic, memory_context=memory_context,
            has_user_turn=has_user_turn, segment=segment,
        )
        return self._omlx.completions(  # type: ignore[union-attr]
            self._settings.summarizer_model,  # type: ignore[union-attr]
            [
                {"role": "system", "content": system},
                {"role": "user", "content": transcript_text},
            ],
            max_tokens=self._settings.summarizer_max_tokens,  # type: ignore[union-attr]
        )

    def _merge(
        self, parts: list[str], focus_topic: str | None, memory_context: str
    ) -> str:
        system = synthesis.build_merge_prompt(focus_topic=focus_topic, memory_context=memory_context)
        joined = "\n\n".join(
            f"--- SEGMENT {index + 1} ---\n{part.strip()}" for index, part in enumerate(parts)
        )
        return self._omlx.completions(  # type: ignore[union-attr]
            self._settings.summarizer_model,  # type: ignore[union-attr]
            [
                {"role": "system", "content": system},
                {"role": "user", "content": joined},
            ],
            max_tokens=self._settings.summarizer_max_tokens,  # type: ignore[union-attr]
        )

    # --- result assembly -----------------------------------------------------------

    def _assemble(
        self, messages: list[dict[str, Any]], summary_text: str, has_user_turn: bool
    ) -> list[dict[str, Any]]:
        system = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]
        candidates = [m for m in non_system if not self._is_summary(m)]
        tail_limit = self._settings.tail_messages if self._settings else 8
        tail = self._sanitize_tail(candidates[-tail_limit:])
        summary_message: dict[str, Any] = {
            "role": "user",
            "content": f"{synthesis.SUMMARY_PREFIX}\n{summary_text}",
            COMPRESSED_SUMMARY_METADATA_KEY: True,
            COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: has_user_turn,
        }
        return system + [summary_message] + tail

    @staticmethod
    def _sanitize_tail(tail: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Guarantee a wire-valid tail: no orphaned tool calls or results.

        1. Drop tool results whose call is not in the tail.
        2. For each assistant tool_calls block: keep it only when its results
           follow contiguously; otherwise strip the calls (keep text content).
        3. Drop any tool message not consumed by a contiguous block.
        """
        call_ids = {
            tc.get("id")
            for m in tail
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
            if isinstance(tc, dict) and tc.get("id")
        }
        surviving = [
            m for m in tail
            if not (m.get("role") == "tool" and m.get("tool_call_id") not in call_ids)
        ]
        final: list[dict[str, Any]] = []
        index = 0
        while index < len(surviving):
            message = surviving[index]
            if message.get("role") == "assistant" and message.get("tool_calls"):
                ids = [
                    tc.get("id") for tc in message["tool_calls"]
                    if isinstance(tc, dict) and tc.get("id")
                ]
                following = surviving[index + 1:index + 1 + len(ids)]
                contiguous = (
                    len(following) == len(ids)
                    and all(f.get("role") == "tool" for f in following)
                    and {f.get("tool_call_id") for f in following} == set(ids)
                )
                if contiguous:
                    final.append(message)
                    final.extend(following)
                    index += 1 + len(ids)
                    continue
                stripped = dict(message)
                stripped.pop("tool_calls", None)
                if synthesis.content_text(stripped.get("content")).strip():
                    final.append(stripped)
                index += 1
                continue
            if message.get("role") == "tool":
                index += 1  # orphaned by stripping or non-contiguous
                continue
            final.append(message)
            index += 1
        return final
