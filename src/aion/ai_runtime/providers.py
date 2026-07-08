"""Provider layer — abstract interface + OllamaProvider implementation.

Architecture rule: The Brain and the rest of the runtime call the
abstract ``AIProvider`` Protocol.  Only this file and ``provider_manager.py``
ever import anything Ollama-specific.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .models import CapabilityRequest, InferenceResult, InferenceStatus
from .settings import OllamaProviderSettings


# ---------------------------------------------------------------------------
# Abstract provider interface
# ---------------------------------------------------------------------------


@runtime_checkable
class AIProvider(Protocol):
    """Every provider must implement this interface.

    The runtime dispatches inference through this Protocol — it never
    calls provider-specific APIs directly.
    """

    provider_name: str

    async def health_check(self) -> tuple[bool, float]:
        """Return (is_healthy, latency_ms)."""
        ...

    async def load_model(self, model_name: str) -> None:
        """Ensure the model is loaded and warm on the provider side."""
        ...

    async def unload_model(self, model_name: str) -> None:
        """Unload the model to free resources."""
        ...

    async def infer(
        self,
        request: CapabilityRequest,
        *,
        model_name: str,
        temperature: float,
        timeout_seconds: float,
    ) -> InferenceResult:
        """Run a complete inference and return the full result."""
        ...

    async def stream_infer(
        self,
        request: CapabilityRequest,
        *,
        model_name: str,
        temperature: float,
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        """Stream inference tokens; caller collects them."""
        ...


# ---------------------------------------------------------------------------
# Ollama provider
# ---------------------------------------------------------------------------


class OllamaProvider:
    """Production provider that communicates with a local Ollama server.

    Uses only the stdlib ``urllib`` — no extra dependencies required.
    Falls back gracefully when Ollama is unreachable.
    """

    provider_name = "ollama"

    def __init__(
        self,
        settings: OllamaProviderSettings,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("aion.ai_runtime.provider.ollama")
        self._base_url = settings.base_url.rstrip("/")

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> tuple[bool, float]:
        """Ping the Ollama /api/tags endpoint."""
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(
                self._get_json("/api/tags"),
                timeout=self._settings.connect_timeout_seconds,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            return True, latency_ms
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            self._logger.debug("Ollama health check failed: %s", exc)
            return False, latency_ms

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    async def load_model(self, model_name: str) -> None:
        """Warm-up the model by sending a minimal prompt."""
        self._logger.info("Loading model '%s' via Ollama...", model_name)
        try:
            payload = {
                "model": model_name,
                "prompt": "",
                "stream": False,
                "options": {"num_predict": 1},
            }
            await asyncio.wait_for(
                self._post_json("/api/generate", payload),
                timeout=self._settings.request_timeout_seconds,
            )
            self._logger.info("Model '%s' loaded via Ollama.", model_name)
        except Exception as exc:
            self._logger.error("Failed to load model '%s': %s", model_name, exc)
            raise RuntimeError(f"Ollama load failed for '{model_name}': {exc}") from exc

    async def unload_model(self, model_name: str) -> None:
        """Signal Ollama to unload the model (keep_alive=0)."""
        self._logger.info("Unloading model '%s' from Ollama...", model_name)
        try:
            payload = {
                "model": model_name,
                "prompt": "",
                "stream": False,
                "keep_alive": 0,
            }
            await asyncio.wait_for(
                self._post_json("/api/generate", payload),
                timeout=self._settings.connect_timeout_seconds,
            )
            self._logger.info("Model '%s' unloaded from Ollama.", model_name)
        except Exception as exc:
            self._logger.warning(
                "Failed to explicitly unload model '%s' (may already be gone): %s",
                model_name,
                exc,
            )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def infer(
        self,
        request: CapabilityRequest,
        *,
        model_name: str,
        temperature: float,
        timeout_seconds: float,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        messages = self._build_messages(request)
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        try:
            data = await asyncio.wait_for(
                self._post_json("/api/chat", payload),
                timeout=timeout_seconds,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            text = data.get("message", {}).get("content", "") if isinstance(data, dict) else ""
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.SUCCESS,
                text=text,
                model_used=model_name,
                provider_used=self.provider_name,
                capability=request.capability,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                duration_ms=elapsed_ms,
                was_streaming=False,
            )
        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.TIMEOUT,
                model_used=model_name,
                provider_used=self.provider_name,
                capability=request.capability,
                duration_ms=elapsed_ms,
                error=f"Inference timed out after {timeout_seconds:.1f}s",
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._logger.error("Inference failed for model '%s': %s", model_name, exc)
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.FAILED,
                model_used=model_name,
                provider_used=self.provider_name,
                capability=request.capability,
                duration_ms=elapsed_ms,
                error=str(exc),
            )

    async def stream_infer(
        self,
        request: CapabilityRequest,
        *,
        model_name: str,
        temperature: float,
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        """Stream tokens from Ollama's /api/chat (ndjson stream)."""
        messages = self._build_messages(request)
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        try:
            async for chunk in self._stream_post("/api/chat", payload, timeout_seconds):
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
        except Exception as exc:
            self._logger.error(
                "Stream inference failed for model '%s': %s", model_name, exc
            )
            return

    # ------------------------------------------------------------------
    # HTTP helpers (stdlib urllib — no extra deps)
    # ------------------------------------------------------------------

    async def _get_json(self, path: str) -> Any:
        import urllib.request
        url = f"{self._base_url}{path}"
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._sync_get_json, url)

    def _sync_get_json(self, url: str) -> Any:
        import urllib.request
        with urllib.request.urlopen(url, timeout=self._settings.connect_timeout_seconds) as resp:
            return json.loads(resp.read().decode())

    async def _post_json(self, path: str, payload: dict) -> Any:
        import urllib.request
        url = f"{self._base_url}{path}"
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._sync_post_json, url, payload)

    def _sync_post_json(self, url: str, payload: dict) -> Any:
        import urllib.request
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self._settings.request_timeout_seconds) as resp:
            return json.loads(resp.read().decode())

    async def _stream_post(
        self, path: str, payload: dict, timeout_seconds: float
    ) -> AsyncIterator[dict]:
        """Yield parsed ndjson chunks from a streaming POST."""
        import urllib.request
        url = f"{self._base_url}{path}"
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        loop = asyncio.get_running_loop()

        def _read_stream():
            chunks = []
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                for line in resp:
                    line = line.strip()
                    if line:
                        try:
                            chunks.append(json.loads(line.decode()))
                        except json.JSONDecodeError:
                            pass
            return chunks

        chunks = await loop.run_in_executor(None, _read_stream)
        for chunk in chunks:
            yield chunk

    @staticmethod
    def _build_messages(request: CapabilityRequest) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        for msg in request.conversation_history:
            messages.append(msg)
        if request.prompt:
            messages.append({"role": "user", "content": request.prompt})
        return messages


# ---------------------------------------------------------------------------
# Mock provider (testing / CI — no real Ollama needed)
# ---------------------------------------------------------------------------


class MockAIProvider:
    """Deterministic provider for unit tests.

    Returns configurable responses without network access.
    """

    provider_name = "mock"

    def __init__(
        self,
        *,
        response: str = "mock response",
        healthy: bool = True,
        latency_ms: float = 5.0,
        fail_inference: bool = False,
    ) -> None:
        self._response = response
        self._healthy = healthy
        self._latency_ms = latency_ms
        self._fail_inference = fail_inference
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.infer_calls: list[CapabilityRequest] = []

    async def health_check(self) -> tuple[bool, float]:
        return self._healthy, self._latency_ms

    async def load_model(self, model_name: str) -> None:
        self.load_calls.append(model_name)

    async def unload_model(self, model_name: str) -> None:
        self.unload_calls.append(model_name)

    async def infer(
        self,
        request: CapabilityRequest,
        *,
        model_name: str,
        temperature: float,
        timeout_seconds: float,
    ) -> InferenceResult:
        self.infer_calls.append(request)
        if self._fail_inference:
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.FAILED,
                model_used=model_name,
                provider_used=self.provider_name,
                capability=request.capability,
                error="mock failure",
            )
        return InferenceResult(
            request_id=request.request_id,
            status=InferenceStatus.SUCCESS,
            text=self._response,
            model_used=model_name,
            provider_used=self.provider_name,
            capability=request.capability,
            prompt_tokens=10,
            completion_tokens=5,
            duration_ms=self._latency_ms,
        )

    async def stream_infer(
        self,
        request: CapabilityRequest,
        *,
        model_name: str,
        temperature: float,
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        self.infer_calls.append(request)
        for word in self._response.split():
            yield word
