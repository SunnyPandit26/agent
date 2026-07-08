"""Health Monitor — periodically checks provider health and logs results."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from .models import HealthCheckResult
from .provider_manager import ProviderManager


@dataclass(slots=True)
class HealthMonitor:
    """Runs periodic health checks on all registered providers.

    Results are cached and exposed for diagnostics.
    """

    provider_manager: ProviderManager
    check_interval_seconds: float = 60.0
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.health")
    )
    _latest: dict[str, HealthCheckResult] = field(default_factory=dict, init=False)
    _monitor_task: asyncio.Task | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Begin background health checks."""
        # Run an initial check immediately
        await self._check_all()
        self._monitor_task = asyncio.create_task(
            self._monitor_loop(), name="aion-health-monitor"
        )
        self._logger.info(
            "Health Monitor started (interval=%.0fs)", self.check_interval_seconds
        )

    async def stop(self) -> None:
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def results(self) -> dict[str, HealthCheckResult]:
        """Latest cached health check results per provider."""
        return dict(self._latest)

    def is_healthy(self, provider_name: str) -> bool:
        result = self._latest.get(provider_name)
        return result.healthy if result else False

    def all_healthy(self) -> bool:
        return all(r.healthy for r in self._latest.values())

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _monitor_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.check_interval_seconds)
                await self._check_all()
        except asyncio.CancelledError:
            pass
        except Exception:
            self._logger.exception("Health monitor loop crashed")

    async def _check_all(self) -> None:
        results = await self.provider_manager.health_check_all()
        for name, result in results.items():
            prev = self._latest.get(name)
            self._latest[name] = result
            if result.healthy:
                self._logger.debug(
                    "Provider '%s' healthy — latency=%.1fms", name, result.latency_ms
                )
            else:
                self._logger.warning(
                    "Provider '%s' unhealthy — %s", name, result.error
                )
                # Log recovery
                if prev and not prev.healthy and result.healthy:
                    self._logger.info("Provider '%s' recovered.", name)
