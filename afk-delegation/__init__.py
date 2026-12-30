"""afk-delegation: when Lorenzo is away, the model never asks — it decides, records, and reports.

With AFK on, a clarify call is blocked and answered with the recommended decision (the first
choice), the decision is recorded, and the model is told to end its reply with an
'AFK decisions' section. State is kept per conversation (a subagent shares its parent's, a
compaction keeps the conversation), in this plugin's own state file — the same keying the
hermes-harness uses, so /afk behaves like /mode and /role.
"""

from __future__ import annotations

import logging
import threading
import time

try:  # Hermes loads this plugin as a package, so the relative import is the normal path.
    from .afk import AFK_NOTE, block_message, decide, pending_note, report_seen
except ImportError:  # pragma: no cover
    # A test runner can load __init__.py directly as a top-level module (the hyphenated plugin
    # directory cannot form a valid package name). Make the sibling module importable then.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from afk import AFK_NOTE, block_message, decide, pending_note, report_seen

logger = logging.getLogger(__name__)
MAX_CONVERSATIONS = 60


class Afk:
    def __init__(self, ctx):
        self.ctx, self.lock = ctx, threading.RLock()
        self.data = ctx.state.get("afk_conversations", default={}) or {}
        self.alias: dict[str, str] = ctx.state.get("afk_alias", default={}) or {}
        self.children: set[str] = set()

    # --- state (the hermes-harness conversation keying) ---------------------------------------
    def key(self, session_id: str, conversation_id: str = "") -> str:
        return conversation_id or self.alias.get(session_id, session_id)

    def effective(self, key: str) -> bool:
        """The AFK state in force: an explicit /afk choice wins, else the profile default
        (plugins.entries.afk-delegation.settings.default_on)."""
        state = self.data.get(key)
        if state is not None and "afk" in state:
            return bool(state["afk"])
        return bool(self.ctx.get_config("default_on", default=False))

    def ensure(self, key: str) -> dict:
        """The conversation's state entry, created on first use with the state in force."""
        state = self.data.get(key)
        if state is None:
            state = {"afk": self.effective(key), "decisions": [], "pending": [], "sent": False}
            self.data[key] = state
        return state

    def save(self, key: str) -> None:
        self.ensure(key)["at"] = time.time()
        for old in sorted(self.data, key=lambda k: self.data[k].get("at", 0))[:-MAX_CONVERSATIONS]:
            del self.data[old]
        self.alias = {s: k for s, k in self.alias.items() if k in self.data}
        self.ctx.state.set("afk_conversations", self.data)
        self.ctx.state.set("afk_alias", self.alias)

    # --- commands -------------------------------------------------------------------------------
    def command(self, raw_args: str = "", *, session_id: str = "") -> str:
        if not session_id:
            return "Send a first message, then toggle AFK delegation."
        key, wanted = self.key(session_id), raw_args.strip().lower()
        if wanted and wanted not in ("on", "off", "status"):
            return "Usage: /afk [on|off|status]. Without a word it toggles."
        with self.lock:
            if wanted == "status":
                return self.status(key)
            on = (wanted == "on") if wanted else not self.effective(key)
            state = self.ensure(key)
            state["afk"] = on
            if on:
                state["sent"] = False  # (re)send the standing note on the next turn
            self.save(key)
            if not on:
                return "AFK delegation off: she asks again."
            return ("AFK delegation on: she never asks — she takes the recommended decision, "
                    "keeps working, and reports every decision at the end of her reply.")

    def status(self, key: str) -> str:
        if not self.effective(key):
            return "AFK delegation: off. /afk to turn it on."
        state = self.data.get(key) or {}
        decisions, pending = state.get("decisions", []), state.get("pending", [])
        head = f"AFK delegation: on. Decisions recorded this conversation: {len(decisions)}."
        if pending:
            lines = "\n".join(f"- {d['q']} → {d['a']}" for d in pending[-10:])
            return f"{head}\nStill unreported:\n{lines}"
        return f"{head} All reported."

    # --- what the model is told ------------------------------------------------------------------
    def before_turn(self, session_id: str = "", **_kwargs):
        if not session_id:
            return None
        with self.lock:
            key = self.key(session_id)
            if not self.effective(key):
                return None
            state = self.ensure(key)
            parts = []
            if not state["sent"]:
                parts.append(AFK_NOTE)
                state["sent"] = True
            if state["pending"]:
                parts.append(pending_note(state["pending"]))
            self.save(key)
        if not parts:
            return None
        return {"context": "[AFK delegation note, not written by Lorenzo]\n" + "\n\n".join(parts)}

    # --- tools ------------------------------------------------------------------------------------
    def guard(self, tool_name: str = "", args=None, session_id: str = "", conversation_id: str = "", **_kwargs):
        if tool_name != "clarify" or not session_id:
            return None
        with self.lock:
            key = self.key(session_id, conversation_id)
            if not self.effective(key):
                return None
            decisions = decide(args if isinstance(args, dict) else {})
            state = self.ensure(key)
            now = time.time()
            for text, answer in decisions:
                entry = {"q": text or "(unparsed question)", "a": answer or "(safest reversible option)", "at": now}
                state["decisions"].append(entry)
                state["pending"].append(entry)
            self.save(key)
            return {"action": "block", "message": block_message(decisions)}

    def after_turn(self, assistant_response="", session_id: str = "", **_kwargs):
        """A reply carrying the 'AFK decisions' section has reported everything pending."""
        if not session_id or not assistant_response:
            return None
        with self.lock:
            key = self.key(session_id)
            state = self.data.get(key)
            if state and state.get("pending") and report_seen(assistant_response):
                state["pending"] = []
                self.save(key)
        return None

    # --- lifecycle --------------------------------------------------------------------------------
    def compacted(self, session_id: str = "", old_session_id: str = "", kind: str = "", **_kwargs):
        if old_session_id:
            with self.lock:
                self.alias[session_id] = self.key(old_session_id)
        if session_id in self.children:
            return
        with self.lock:
            key = self.key(old_session_id or session_id)
            if kind in ("summarize", "provider_native"):
                state = self.data.get(key)
                if state:
                    state["sent"] = False  # the summary may have lost the note: send it again
            self.save(key)

    def child(self, parent_session_id: str = "", child_session_id: str = "", **_kwargs):
        with self.lock:
            self.children.add(child_session_id)
            self.alias[child_session_id] = self.key(parent_session_id)

    def deleted(self, session_id: str = "", deleted_ids=None, **_kwargs):
        with self.lock:
            gone = {session_id, *(deleted_ids or [])}
            if gone & set(self.data):
                self.data = {k: v for k, v in self.data.items() if k not in gone}
                self.ctx.state.set("afk_conversations", self.data)


def register(ctx) -> None:
    a = Afk(ctx)
    ctx.register_command("afk", a.command,
                         description="AFK delegation: never ask, decide with the recommended option, report at the end",
                         args_hint="[on|off|status]")
    for hook, fn in {"pre_llm_call": a.before_turn, "pre_tool_call": a.guard, "post_llm_call": a.after_turn,
                     "post_compaction": a.compacted, "subagent_start": a.child,
                     "on_session_delete": a.deleted}.items():
        ctx.register_hook(hook, fn)