"""Inference Manager — executes capability requests through the full pipeline.

Flow::

    CapabilityRequest
        ↓ CapabilityRouter.route(capability) → ModelRecord
        ↓ provider.infer(request, model=record.name)
        ↓ telemetry.record(result)
        ↓ scheduler.release(model_name)
        → InferenceResult

Fallback: if no model is available and fallback_to_rule_based is True,
returns a rule-based response so the Brain is never left empty-handed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from .models import CapabilityRequest, InferenceResult, InferenceStatus
from .provider_manager import ProviderManager
from .router import CapabilityRouter
from .scheduler import ModelScheduler
from .settings import AIRuntimeSettings
from .telemetry import TelemetryManager


@dataclass(slots=True)
class InferenceManager:
    """Executes inference requests end-to-end.

    This is the only entry-point for actual model calls.
    """

    router: CapabilityRouter
    scheduler: ModelScheduler
    provider_manager: ProviderManager
    telemetry: TelemetryManager
    settings: AIRuntimeSettings
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.inference")
    )
    _active_count: int = field(default=0, init=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def active_requests(self) -> int:
        return self._active_count

    async def infer(self, request: CapabilityRequest) -> InferenceResult:
        """Run a single inference request and return the result."""
        self._active_count += 1
        self._logger.info(
            "Inference start — request_id=%s capability='%s'",
            request.request_id,
            request.capability,
        )
        try:
            result = await self._run(request)
        finally:
            self._active_count -= 1

        self.telemetry.record(result)
        self._logger.info(
            "Inference end — request_id=%s status=%s model='%s' duration_ms=%.1f",
            result.request_id,
            result.status.value,
            result.model_used,
            result.duration_ms,
        )
        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run(self, request: CapabilityRequest) -> InferenceResult:
        t0 = time.perf_counter()

        # Route to a ready model
        record = await self.router.route(request.capability)

        if record is None:
            # No model available
            if self.settings.fallback_to_rule_based:
                return self._rule_based_fallback(request, t0)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.MODEL_UNAVAILABLE,
                capability=request.capability,
                duration_ms=elapsed_ms,
                error=f"No model available for capability '{request.capability}'.",
            )

        record.mark_busy()
        try:
            provider = self.provider_manager.get_or_raise(record.provider)
            temperature = (
                request.temperature
                if request.temperature is not None
                else record.temperature
            )
            timeout = (
                request.timeout_seconds
                if request.timeout_seconds is not None
                else self.settings.providers.ollama.request_timeout_seconds
            )

            if request.stream and record.supports_streaming:
                result = await self._collect_stream(
                    request, provider=provider, model_name=record.name,
                    temperature=temperature, timeout=timeout, t0=t0,
                )
            else:
                result = await provider.infer(
                    request,
                    model_name=record.name,
                    temperature=temperature,
                    timeout_seconds=timeout,
                )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._logger.exception("Unexpected error during inference")
            result = InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.FAILED,
                model_used=record.name,
                provider_used=record.provider,
                capability=request.capability,
                duration_ms=elapsed_ms,
                error=str(exc),
            )
        finally:
            await self.scheduler.release(record.name)

        return result

    async def _collect_stream(
        self,
        request: CapabilityRequest,
        *,
        provider,
        model_name: str,
        temperature: float,
        timeout: float,
        t0: float,
    ) -> InferenceResult:
        """Collect all stream chunks into a single result."""
        tokens: list[str] = []
        try:
            async for chunk in provider.stream_infer(
                request,
                model_name=model_name,
                temperature=temperature,
                timeout_seconds=timeout,
            ):
                tokens.append(chunk)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.FAILED,
                model_used=model_name,
                provider_used=provider.provider_name,
                capability=request.capability,
                duration_ms=elapsed_ms,
                was_streaming=True,
                error=str(exc),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        text = " ".join(tokens)
        return InferenceResult(
            request_id=request.request_id,
            status=InferenceStatus.SUCCESS,
            text=text,
            model_used=model_name,
            provider_used=provider.provider_name,
            capability=request.capability,
            duration_ms=elapsed_ms,
            was_streaming=True,
        )

    def _rule_based_fallback(
        self, request: CapabilityRequest, t0: float
    ) -> InferenceResult:
        """Return a deterministic fallback when no model is configured."""
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._logger.info(
            "Using rule-based fallback for capability '%s' (no model configured).",
            request.capability,
        )
        text = (
            f"[AION] No AI model is configured for capability '{request.capability}'. "
            "Configure a model in ai_runtime.models in your settings.json to enable AI responses."
        )
        return InferenceResult(
            request_id=request.request_id,
            status=InferenceStatus.FALLBACK,
            text=text,
            capability=request.capability,
            duration_ms=elapsed_ms,
            was_fallback=True,
        )
