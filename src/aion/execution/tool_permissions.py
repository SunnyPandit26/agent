"""Security manager for declaring, authorizing, and auditing tool permissions."""

from __future__ import annotations

import logging
from uuid import UUID

from ..core.event_bus import Event, EventBus


class ToolPermissionManager:
    """Enforces execution sandbox permissions and triggers approval events."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        default_allowed: set[str] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.execution.permission_manager")
        # Global set of allowed permissions (default settings)
        self._allowed_permissions: set[str] = default_allowed if default_allowed is not None else {
            "filesystem",
            "browser",
            "clipboard",
            "camera",
            "microphone",
        }
        # Tool-specific permissions mapping: tool_name -> set(allowed_permissions)
        self._tool_overrides: dict[str, set[str]] = {}
        self.request_count = 0

    def grant_permission(self, permission: str) -> None:
        """Globally allow a specific permission type."""
        self._allowed_permissions.add(permission)
        self._logger.info("Globally granted permission: %s", permission)

    def revoke_permission(self, permission: str) -> None:
        """Globally revoke a specific permission type."""
        self._allowed_permissions.discard(permission)
        self._logger.info("Globally revoked permission: %s", permission)

    def grant_tool_permission(self, tool_name: str, permission: str) -> None:
        """Allow a specific permission for a particular tool name."""
        if tool_name not in self._tool_overrides:
            self._tool_overrides[tool_name] = set()
        self._tool_overrides[tool_name].add(permission)
        self._logger.info("Granted permission '%s' to tool '%s'", permission, tool_name)

    def revoke_tool_permission(self, tool_name: str, permission: str) -> None:
        """Revoke a specific permission for a particular tool name."""
        if tool_name in self._tool_overrides:
            self._tool_overrides[tool_name].discard(permission)
            self._logger.info("Revoked permission '%s' from tool '%s'", permission, tool_name)

    async def verify_permission(
        self, tool_name: str, permission: str, execution_id: UUID | None = None
    ) -> bool:
        """Verify whether a tool is authorized to perform an action.

        Publishes PermissionRequested, followed by PermissionGranted or PermissionDenied.
        """
        self.request_count += 1
        exec_id_str = str(execution_id) if execution_id else ""

        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="PermissionRequested",
                    payload={"tool_name": tool_name, "permission": permission, "execution_id": exec_id_str},
                    source="permission_manager",
                )
            )

        # Check tool-specific overrides first, then global registry
        tool_allowed = self._tool_overrides.get(tool_name, set())
        is_granted = (permission in tool_allowed) or (permission in self._allowed_permissions)

        if is_granted:
            self._logger.info("Permission '%s' GRANTED for tool '%s'", permission, tool_name)
            if self._event_bus:
                await self._event_bus.publish(
                    Event(
                        name="PermissionGranted",
                        payload={"tool_name": tool_name, "permission": permission, "execution_id": exec_id_str},
                        source="permission_manager",
                    )
                )
            return True
        else:
            self._logger.warning("Permission '%s' DENIED for tool '%s'", permission, tool_name)
            if self._event_bus:
                await self._event_bus.publish(
                    Event(
                        name="PermissionDenied",
                        payload={"tool_name": tool_name, "permission": permission, "execution_id": exec_id_str},
                        source="permission_manager",
                    )
                )
            return False
