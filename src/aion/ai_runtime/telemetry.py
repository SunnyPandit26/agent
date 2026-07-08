"""Telemetry Manager — records, aggregates and exposes inference metrics."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .models import InferenceResult, InferenceTelemetryRecord, InferenceStatus
from .settings import TelemetrySettings


@dataclass(slots=True)
class TelemetryManager:
    """Collects inference telemetry without blocking the hot path.

    All writes are synchronous and O(1) — the deque provides automatic
    bounded history via ``maxlen``.
    """

    settings: TelemetrySettings
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.telemetry")
    )
    _history: deque = field(init=False, repr=False)
    _total_inferences: int = field(default=0, init=False)
    _total_errors: int = field(default=0, init=False)
    _slow_inferences: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=self.settings.max_history_entries)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, result: InferenceResult) -> None:
        """Record a completed inference result."""
        if not self.settings.enabled:
            return

        self._total_inferences += 1
        if not result.succeeded:
            self._total_errors += 1

        slow = result.duration_ms / 1000 > self.settings.slow_inference_threshold_seconds
        if slow:
            self._slow_inferences += 1
            self._logger.warning(
                "Slow inference detected — model='%s' duration=%.1fms capability='%s'",
                result.model_used,
                result.duration_ms,
                result.capability,
            )

        rec = InferenceTelemetryRecord(
            request_id=result.request_id,
            capability=result.capability,
            model_used=result.model_used,
            provider_used=result.provider_used,
            status=result.status,
            duration_ms=result.duration_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            was_fallback=result.was_fallback,
            error=result.error,
        )
        self._history.append(rec)

        self._logger.debug(
            "Telemetry recorded — model='%s' capability='%s' status=%s "
            "duration_ms=%.1f tokens=%d/%d",
            result.model_used,
            result.capability,
            result.status.value,
            result.duration_ms,
            result.prompt_tokens,
            result.completion_tokens,
        )

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    @property
    def total_inferences(self) -> int:
        return self._total_inferences

    @property
    def total_errors(self) -> int:
        return self._total_errors

    @property
    def slow_inferences(self) -> int:
        return self._slow_inferences

    def recent(self, n: int = 10) -> list[InferenceTelemetryRecord]:
        """Return the *n* most recent records (newest last)."""
        history = list(self._history)
        return history[-n:]

    def summary(self) -> dict:
        """Return aggregate statistics as a plain dict."""
        history = list(self._history)
        if not history:
            return {
                "total_inferences": 0,
                "total_errors": 0,
                "slow_inferences": 0,
                "average_duration_ms": 0.0,
                "by_capability": {},
                "by_model": {},
            }

        avg_duration = sum(r.duration_ms for r in history) / len(history)

        by_cap: dict[str, int] = {}
        by_model: dict[str, int] = {}
        for r in history:
            by_cap[r.capability] = by_cap.get(r.capability, 0) + 1
            by_model[r.model_used] = by_model.get(r.model_used, 0) + 1

        return {
            "total_inferences": self._total_inferences,
            "total_errors": self._total_errors,
            "slow_inferences": self._slow_inferences,
            "average_duration_ms": round(avg_duration, 1),
            "by_capability": by_cap,
            "by_model": by_model,
        }
