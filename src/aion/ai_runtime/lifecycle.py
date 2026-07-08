"""Model Lifecycle Manager — safe state transitions for every model.

Enforces the state machine:

    UNLOADED → LOADING → READY ⇄ BUSY → UNLOADING → UNLOADED
                              ↓
                            FAILED

Retries are managed here.  Cancellation is supported via asyncio.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from .models import ModelRecord, ModelState
from .provider_manager import ProviderManager
from .registry import ModelRegistry
from .settings import SchedulerSettings


@dataclass(slots=True)
class ModelLifecycleManager:
    """Loads, unloads, and retries models using safe state transitions.

    Only one load per model can run at a time — a lock per-model enforces this.
    """

    registry: ModelRegistry
    provider_manager: ProviderManager
    settings: SchedulerSettings
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.lifecycle")
    )
    _model_locks: dict[str, asyncio.Lock] = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ensure_ready(self, model_name: str) -> bool:
        """Ensure *model_name* is READY, loading it if necessary.

        Returns True on success, False on failure.
        """
        record = self.registry.get(model_name)
        if record is None:
            self._logger.error("Model '%s' not in registry.", model_name)
            return False

        if record.state == ModelState.READY:
            return True

        if record.state == ModelState.FAILED:
            self._logger.warning(
                "Model '%s' is in FAILED state — attempting recovery load.", model_name
            )

        lock = self._lock_for(model_name)
        async with lock:
            # Re-check after acquiring the lock
            if record.state == ModelState.READY:
                return True
            return await self._load(record)

    async def request_unload(self, model_name: str) -> bool:
        """Gracefully unload *model_name*.  Returns True if unloaded."""
        record = self.registry.get(model_name)
        if record is None:
            return False
        if record.state in (ModelState.UNLOADED, ModelState.UNLOADING):
            return True

        lock = self._lock_for(model_name)
        async with lock:
            return await self._unload(record)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _lock_for(self, model_name: str) -> asyncio.Lock:
        if model_name not in self._model_locks:
            self._model_locks[model_name] = asyncio.Lock()
        return self._model_locks[model_name]

    async def _load(self, record: ModelRecord) -> bool:
        """Attempt to load the model, with retries."""
        max_attempts = max(1, self.settings.max_concurrent_models)
        # Actually we retry up to 2 times for resilience
        for attempt in range(1, 3):
            try:
                record.mark_loading()
                self._logger.info(
                    "Loading model '%s' (attempt %d) via provider '%s'...",
                    record.name,
                    attempt,
                    record.provider,
                )
                provider = self.provider_manager.get_or_raise(record.provider)
                await asyncio.wait_for(
                    provider.load_model(record.name),
                    timeout=self.settings.load_timeout_seconds,
                )
                record.mark_ready()
                self._logger.info(
                    "Model '%s' READY — load_time=%.1fs",
                    record.name,
                    record.load_duration_seconds,
                )
                return True
            except asyncio.CancelledError:
                record.mark_failed("load cancelled")
                self._logger.warning("Model '%s' load was cancelled.", record.name)
                raise
            except Exception as exc:
                error_msg = str(exc)
                self._logger.warning(
                    "Model '%s' load attempt %d failed: %s", record.name, attempt, error_msg
                )
                if attempt < 2:
                    await asyncio.sleep(1.0)
                else:
                    record.mark_failed(error_msg)
                    self._logger.error(
                        "Model '%s' failed to load after %d attempts.", record.name, attempt
                    )
        return False

    async def _unload(self, record: ModelRecord) -> bool:
        """Unload the model from the provider."""
        try:
            record.mark_unloading()
            self._logger.info("Unloading model '%s'...", record.name)
            provider = self.provider_manager.get_or_raise(record.provider)
            await provider.unload_model(record.name)
            record.mark_unloaded()
            self._logger.info("Model '%s' unloaded.", record.name)
            return True
        except Exception as exc:
            self._logger.error("Failed to unload model '%s': %s", record.name, exc)
            # Reset to UNLOADED even on failure — prevent stuck state
            record.mark_unloaded()
            return False
