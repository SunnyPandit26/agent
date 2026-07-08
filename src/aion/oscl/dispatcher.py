"""Input event dispatcher for the Operating System Control Layer."""

from __future__ import annotations

import inspect
import logging
from typing import Any, Awaitable, Callable

from ..core.event_bus import Event, EventBus
from .permissions import PermissionManager
from .safety import SafetyPolicy


class InputDispatcher:
    """Orchestrates permission checking, safety mode filters, and EventBus publishing for all OS input events."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        permission_manager: PermissionManager | None = None,
        safety_policy: SafetyPolicy | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._permission_manager = permission_manager or PermissionManager()
        self._safety_policy = safety_policy or SafetyPolicy()
        self._logger = logger or logging.getLogger("aion.oscl.dispatcher")

    async def dispatch(
        self,
        event_name: str,
        operation: str,
        payload: dict[str, Any],
        action: Callable[[], Any] | Callable[[], Awaitable[Any]],
    ) -> Any:
        """Process an OS interaction by validating permissions, checking safety mode, publishing event, and running action."""
        # 1. Check permissions
        if not self._permission_manager.check_permission(operation, payload):
            self._logger.warning("Operation '%s' rejected by PermissionManager", operation)
            raise PermissionError(f"Permission denied for operation: {operation}")

        # 2. Check safety/dry run policy
        should_run = self._safety_policy.should_execute(operation, payload)

        # 3. Publish EventBus event
        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name=event_name,
                    payload=payload,
                    source="oscl_dispatcher",
                )
            )

        # 4. If simulation mode is enabled, log it and return simulated success
        if self._safety_policy.simulation:
            self._logger.info("[SIMULATION] Executed operation '%s' with params: %s", operation, payload)
            return "simulated_success"

        # 5. Execute actual action if allowed
        if should_run:
            if inspect.iscoroutinefunction(action):
                return await action()  # type: ignore
            else:
                return action()
        else:
            self._logger.info("[DRY RUN] Skipped execution of operation '%s'", operation)
            return "dry_run_success"
