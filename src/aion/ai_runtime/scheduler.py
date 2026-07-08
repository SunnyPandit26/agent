"""Model Scheduler — decides which model to load, reuse, or unload.

Principles:
- Never load all models at startup.
- Load on demand, unload idle models automatically.
- Prefer reuse of already-loaded models.
- Respect max_concurrent_models limit.
- Block requests that would exceed resource limits.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from .lifecycle import ModelLifecycleManager
from .models import ModelRecord, ModelState
from .registry import ModelRegistry
from .resource_manager import ResourceManager
from .settings import SchedulerSettings


@dataclass(slots=True)
class ModelScheduler:
    """Decides model selection and enforces concurrency + resource limits."""

    registry: ModelRegistry
    lifecycle: ModelLifecycleManager
    resources: ResourceManager
    settings: SchedulerSettings
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.scheduler")
    )
    _eviction_task: asyncio.Task | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the idle-eviction background loop."""
        if self._eviction_task is not None and not self._eviction_task.done():
            return
        self._eviction_task = asyncio.create_task(
            self._eviction_loop(), name="aion-model-eviction"
        )
        self._logger.info(
            "Model Scheduler started (eviction_interval=%.1fs max_concurrent=%d)",
            self.settings.idle_eviction_interval_seconds,
            self.settings.max_concurrent_models,
        )

    async def stop(self) -> None:
        """Stop the eviction loop."""
        if self._eviction_task is not None:
            self._eviction_task.cancel()
            try:
                await self._eviction_task
            except asyncio.CancelledError:
                pass
        self._logger.info("Model Scheduler stopped.")

    # ------------------------------------------------------------------
    # Core scheduling API
    # ------------------------------------------------------------------

    async def acquire(self, capability: str) -> ModelRecord | None:
        """Select and ensure a model is READY for the given capability.

        Steps:
        1. Find the best candidate.
        2. Check resource headroom.
        3. Possibly evict an idle model to make room.
        4. Load the candidate if necessary.

        Returns the READY record, or None if scheduling failed.
        """
        record = self.registry.find_best_for_capability(capability)
        if record is None:
            self._logger.warning(
                "No model registered for capability '%s'.", capability
            )
            return None

        # Fast path: already ready
        if record.state == ModelState.READY:
            self._logger.debug("Reusing ready model '%s' for capability '%s'.", record.name, capability)
            return record

        # Check concurrent load limit
        loaded_count = len(self.registry.loaded())
        if loaded_count >= self.settings.max_concurrent_models:
            # Try to evict an idle model first
            evicted = await self._evict_one_idle()
            if not evicted:
                self._logger.warning(
                    "Cannot load model '%s' — max_concurrent_models=%d reached and no idle model to evict.",
                    record.name,
                    self.settings.max_concurrent_models,
                )
                return None

        # Check resource headroom
        if not self.resources.can_load_model(record.required_ram_mb, record.required_vram_mb):
            self._logger.warning(
                "Insufficient resources to load model '%s'.", record.name
            )
            return None

        # Load the model
        success = await self.lifecycle.ensure_ready(record.name)
        if not success:
            self._logger.error("Scheduling failed — model '%s' could not be loaded.", record.name)
            return None

        return record

    async def release(self, model_name: str) -> None:
        """Mark a model as no longer busy (returns it to READY)."""
        record = self.registry.get(model_name)
        if record is not None and record.state == ModelState.BUSY:
            record.mark_ready_from_busy()

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    async def _evict_one_idle(self) -> bool:
        """Unload the most-idle READY model.  Returns True if evicted."""
        idle = self.registry.idle()
        if not idle:
            return False
        # Pick the model idle the longest
        target = max(
            idle,
            key=lambda r: (
                (r.last_used_at or r.load_completed_at).timestamp()
                if (r.last_used_at or r.load_completed_at)
                else 0
            ),
        )
        self._logger.info("Evicting idle model '%s'.", target.name)
        return await self.lifecycle.request_unload(target.name)

    async def _eviction_loop(self) -> None:
        """Periodically unload idle models."""
        try:
            while True:
                await asyncio.sleep(self.settings.idle_eviction_interval_seconds)
                idle = self.registry.idle()
                for record in idle:
                    self._logger.info(
                        "Auto-evicting idle model '%s' (keep_alive=%.0fs).",
                        record.name,
                        record.keep_alive_seconds,
                    )
                    await self.lifecycle.request_unload(record.name)
        except asyncio.CancelledError:
            pass
        except Exception:
            self._logger.exception("Eviction loop crashed")
