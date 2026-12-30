"""afk.afk — the pure logic of AFK delegation: what decision the plugin makes for a blocked
clarify call, and the messages that carry it. No Hermes imports; fully testable on its own.
"""

from __future__ import annotations

import json
import re

# The clarify UI marks the recommended option; the model writes the choices, so the marker is
# usually absent, but strip it when a model copies it verbatim.
_RECOMMENDED = re.compile(r"\s*\((?:Recommended|Consigliato)\)\s*$", re.I)

# Shown to the model once per conversation (and again after a compaction) while AFK is on.
AFK_NOTE = (
    "AFK delegation is ON. Lorenzo is away and cannot answer anything for the rest of this session. "
    "Never ask questions: not with the clarify tool (it is blocked and answered for you), and not in "
    "your reply text. When you need a decision, take the option you would have recommended — the first "
    "choice — proceed, and move on. Every decision you make this way is recorded automatically. "
    "Your final reply must end with a section titled 'AFK decisions' listing each decision and the "
    "option taken."
)


def clarify_questions(args):
    """Normalize a clarify call's arguments into [(question text, choices)] pairs.

    Handles the direct shape ({"questions": [...]}) and the deferred tool_call bridge shape
    ({"name": "clarify", "arguments": "<json>"}), plus junk: anything unparseable gives [].
    """
    if not isinstance(args, dict):
        return []
    questions = args.get("questions")
    if not isinstance(questions, list):
        inner = args.get("arguments")
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except ValueError:
                inner = None
        if isinstance(inner, dict):
            questions = inner.get("questions")
    if not isinstance(questions, list):
        return []
    out = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        text = str(q.get("question", "")).strip()
        choices = q.get("choices")
        choices = [str(c).strip() for c in choices if str(c).strip()] if isinstance(choices, list) else []
        out.append((text, choices))
    return out


def auto_answer(choices):
    """The decision AFK makes: the first choice (the recommended one), minus the UI marker.
    Empty when no choices were offered — the model then picks the safest reversible option."""
    if not choices:
        return ""
    return _RECOMMENDED.sub("", choices[0]).strip()


def decide(args):
    """[(question, answer)] for a clarify call; an empty answer means 'the model decides'."""
    return [(text, auto_answer(choices)) for text, choices in clarify_questions(args)]


def block_message(decisions):
    """The tool result returned in place of the clarify question: the decisions made for the
    model, the order not to ask again, and the report obligation."""
    if decisions:
        lines = []
        for text, answer in decisions:
            label = text or "(question text missing)"
            lines.append(f"- {label} → {answer}" if answer
                         else f"- {label} → no choices were offered: take the safest reversible option and say which one")
        body = "\n".join(lines)
    else:
        body = "- (the question could not be parsed) → take the safest reversible option and say which one"
    return (
        "AFK delegation is on: Lorenzo is away and cannot answer, so this question was not asked. "
        "Do not ask it again, in any form. The decisions below were made for you — apply them and "
        "continue:\n"
        f"{body}\n"
        "They are recorded by the plugin. Your final reply must end with an 'AFK decisions' section "
        "listing every decision made this session."
    )


def pending_note(pending):
    """A one-turn reminder of the decisions not yet included in a final reply."""
    if not pending:
        return ""
    lines = [f"- {d['q']} → {d['a']}" for d in pending[-10:]]
    extra = f"\n(+{len(pending) - 10} earlier decisions, already recorded)" if len(pending) > 10 else ""
    return ("AFK decisions still unreported — include them in your final reply's 'AFK decisions' "
            "section:\n" + "\n".join(lines) + extra)


def report_seen(text):
    """True when the model's reply already carries the AFK decisions report."""
    return bool(text) and "AFK decisions" in str(text)