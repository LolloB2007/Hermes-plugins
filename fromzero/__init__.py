"""FromZero — smart compaction for Hermes Agent.

The compaction message is built from zero: a summarizer model synthesizes a
fresh handoff from the full raw transcript on every compaction. No template,
no incremental summary updates. Only the CURRENT state of files is carried
forward; change history is delegated to ``git diff``.

Activation (config.yaml):

    context:
      engine: "fromzero"

The engine is registered as a context-engine provider; Hermes only activates
it when ``context.engine`` names it.
"""

from hermes_sdk import Plugin

from .engine import FromZeroEngine

plugin = Plugin()
_engine = FromZeroEngine()
plugin.provider(_engine)


@plugin.setup
def _activate(ctx) -> None:
    """Wire profile services (settings) into the engine at activation."""
    _engine.configure(ctx.services)
