"""Capability Router — resolves a capability name to the right model.

The Brain calls the router with a capability name.
The router knows nothing about model names — it delegates to the scheduler.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .models import ModelRecord
from .scheduler import ModelScheduler


@dataclass(slots=True)
class CapabilityRouter:
    """Maps capability requests to model records via the scheduler.

    This is the single choke-point between the Brain's capability-based
    vocabulary and the runtime's model-aware internals.
    """

    scheduler: ModelScheduler
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.router")
    )

    async def route(self, capability: str) -> ModelRecord | None:
        """Return a READY model for *capability*, or None.

        The returned model has already been loaded (or was already warm).
        The caller is responsible for calling :meth:`ModelScheduler.release`
        when inference is complete.
        """
        self._logger.debug("Routing capability '%s'", capability)
        record = await self.scheduler.acquire(capability)
        if record is None:
            self._logger.warning(
                "No model available for capability '%s'.", capability
            )
        else:
            self._logger.debug(
                "Routed capability '%s' → model='%s' provider='%s'",
                capability,
                record.name,
                record.provider,
            )
        return record
