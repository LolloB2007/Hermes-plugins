"""Minimal oMLX HTTP client: model status/load/unload + chat completions.

oMLX (http://127.0.0.1:9140 by default) serves one model family at a time
under a memory ceiling. The fromzero engine swaps the summarizer model in
around a compaction and restores the harness's working model afterwards.

Endpoints used (all Bearer-auth with the oMLX API key):
  GET  /v1/models/status            loaded flags + memory accounting
  POST /v1/models/{id}/load        blocks until the model is loaded
  POST /v1/models/{id}/unload      aborts active streams, then unloads
  POST /v1/chat/completions        the summarizer call itself

Standard library only (urllib) — the plugin carries no dependencies.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional, Sequence

logger = logging.getLogger("fromzero.omlx")

LOAD_TIMEOUT = 600.0
UNLOAD_TIMEOUT = 120.0
POLL_INTERVAL = 2.0


class OmlxError(RuntimeError):
    """Any oMLX interaction failure (network, HTTP, empty response)."""


class OmlxClient:
    def __init__(
        self,
        base_url: str,
        *,
        api_key_cmd: str | None = None,
        api_key: str | None = None,
        timeout: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key_cmd = api_key_cmd
        self._api_key = api_key
        self._timeout = timeout
        self._cached_key: str | None = None

    # --- credentials -------------------------------------------------------

    @property
    def api_key(self) -> str:
        if self._cached_key:
            return self._cached_key
        if self._api_key:
            self._cached_key = self._api_key
            return self._cached_key
        if self._api_key_cmd:
            try:
                out = subprocess.run(
                    self._api_key_cmd, shell=True, capture_output=True,
                    text=True, timeout=10, check=True,
                )
                key = out.stdout.strip()
                if key:
                    self._cached_key = key
                    return key
            except (subprocess.SubprocessError, OSError) as exc:
                raise OmlxError(f"omlx_api_key_cmd failed: {exc}") from exc
        raise OmlxError(
            "no oMLX API key: set omlx_api_key_cmd or omlx_api_key in the "
            "fromzero plugin settings"
        )

    # --- transport ----------------------------------------------------------

    def _request(
        self, method: str, path: str, body: Any = None, *, timeout: float | None = None
    ) -> Any:
        url = self.base_url + path
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Authorization", f"Bearer {self.api_key}")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout or self._timeout) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode()[:400]
            except OSError:
                pass
            raise OmlxError(f"HTTP {exc.code} {method} {path}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise OmlxError(f"{method} {path}: {exc}") from exc

    @staticmethod
    def _quote(model_id: str) -> str:
        return urllib.parse.quote(model_id, safe="")

    # --- model management ----------------------------------------------------

    def status(self) -> dict[str, Any]:
        out = self._request("GET", "/v1/models/status")
        return out if isinstance(out, dict) else {}

    def loaded_models(self) -> set[str]:
        try:
            status = self.status()
        except OmlxError as exc:
            logger.warning("fromzero: status probe failed: %s", exc)
            return set()
        return {
            m.get("id") for m in status.get("models", [])
            if isinstance(m, dict) and m.get("loaded")
        }

    def load(self, model_id: str, *, timeout: float = LOAD_TIMEOUT) -> None:
        """Load a model; blocks until loading completes (server-side)."""
        self._request("POST", f"/v1/models/{self._quote(model_id)}/load", body={}, timeout=timeout)

    def unload(self, model_id: str, *, timeout: float = UNLOAD_TIMEOUT) -> None:
        """Unload a model, polling until it is gone (202 = aborting streams)."""
        try:
            self._request("POST", f"/v1/models/{self._quote(model_id)}/unload", body={}, timeout=timeout)
        except OmlxError as exc:
            if "HTTP 400" in str(exc):  # already unloaded
                return
            raise
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if model_id not in self.loaded_models():
                return
            time.sleep(POLL_INTERVAL)
        raise OmlxError(f"unload of {model_id} did not complete within {timeout:.0f}s")

    # --- summarizer call ------------------------------------------------------

    def completions(
        self,
        model: str,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        timeout: float | None = None,
    ) -> str:
        body = {"model": model, "messages": list(messages), "max_tokens": max_tokens}
        out = self._request("POST", "/v1/chat/completions", body=body, timeout=timeout)
        choices = out.get("choices") if isinstance(out, dict) else None
        if not choices:
            raise OmlxError(f"empty completions response: {str(out)[:200]}")
        message = choices[0].get("message") or {}
        return str(message.get("content") or "")

    # --- swap orchestration ----------------------------------------------------

    def ensure_summarizer(self, summarizer_model: str, main_model: str | None) -> bool:
        """Make the summarizer model available; evict ``main_model`` if needed.

        Returns True when ``main_model`` was unloaded and the caller MUST
        restore it afterwards (see :meth:`restore_main`).
        """
        loaded = self.loaded_models()
        if summarizer_model in loaded:
            return False
        unloaded_main = False
        if main_model and main_model in loaded and main_model != summarizer_model:
            self.unload(main_model)
            unloaded_main = True
        self.load(summarizer_model)
        return unloaded_main

    def restore_main(
        self, summarizer_model: str, main_model: str | None, unloaded_main: bool
    ) -> None:
        """Free the summarizer and reload the harness's working model."""
        try:
            if summarizer_model in self.loaded_models():
                self.unload(summarizer_model)
        except OmlxError as exc:
            logger.warning("fromzero: could not unload summarizer %s: %s", summarizer_model, exc)
        if unloaded_main and main_model:
            try:
                self.load(main_model)
            except OmlxError as exc:
                logger.error(
                    "fromzero: FAILED to reload main model %s: %s — the harness "
                    "may need a manual model reload before the next turn",
                    main_model, exc,
                )
