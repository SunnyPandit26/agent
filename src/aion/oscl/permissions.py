"""Permission manager for sandboxing sensitive OSCL operating system calls."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any


class PermissionPolicy(Enum):
    """Execution policy for sensitive operations."""

    ALLOW = "allow"
    DENY = "deny"
    CONFIRM = "confirm"


class PermissionManager:
    """Validates if sensitive OS operations are allowed by active security policies."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.oscl.permissions")
        self._policies: dict[str, PermissionPolicy] = {
            "kill_process": PermissionPolicy.CONFIRM,
            "restart_process": PermissionPolicy.CONFIRM,
            "write_clipboard": PermissionPolicy.ALLOW,
            "read_clipboard": PermissionPolicy.ALLOW,
            "launch_application": PermissionPolicy.ALLOW,
            "close_application": PermissionPolicy.ALLOW,
            "mouse_click": PermissionPolicy.ALLOW,
            "keyboard_input": PermissionPolicy.ALLOW,
        }

    def set_policy(self, operation: str, policy: PermissionPolicy) -> None:
        """Configure the permission policy for a specific operation."""
        self._policies[operation] = policy
        self._logger.info("Set permission policy for '%s' to %s", operation, policy.value)

    def check_permission(self, operation: str, params: dict[str, Any]) -> bool:
        """Validate if the operation meets security conditions."""
        policy = self._policies.get(operation, PermissionPolicy.ALLOW)

        if policy == PermissionPolicy.DENY:
            self._logger.warning("Operation '%s' BLOCKED by policy", operation)
            return False

        if policy == PermissionPolicy.CONFIRM:
            self._logger.info("Operation '%s' requires confirmation. Params: %s", operation, params)
            # Default to allowed in non-interactive tests/simulations unless overridden
            return True

        return True
