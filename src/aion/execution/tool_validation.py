"""Validation engine for validating inputs, outputs, schemas, platform support, and dependencies."""

from __future__ import annotations

import logging
import platform
from typing import Any
from uuid import UUID

from .tool_base import Tool
from .tool_models import ToolExecutionResult
from .tool_permissions import ToolPermissionManager


class ToolExecutionValidator:
    """Validator that runs all pre-execution and post-execution checks."""

    def __init__(
        self,
        permission_manager: ToolPermissionManager,
        logger: logging.Logger | None = None,
    ) -> None:
        self.permission_manager = permission_manager
        self._logger = logger or logging.getLogger("aion.execution.validation")

    async def validate_pre_execution(
        self,
        tool: Tool,
        request_data: Any,
        execution_id: UUID,
    ) -> str | None:
        """Validate input parameters, permissions, platform support, and dependencies.

        Returns
        -------
        error_message: str | None
            None if all validations pass, otherwise the error reason.
        """
        # 1. Platform support check
        current_platform = platform.system().lower()
        supported = tool.descriptor.supported_platforms
        if supported and current_platform not in {p.lower() for p in supported}:
            return f"Platform '{current_platform}' is not supported by tool '{tool.descriptor.name}'."

        # 2. Permissions validation
        for perm in tool.descriptor.permissions:
            authorized = await self.permission_manager.verify_permission(
                tool.descriptor.name, perm, execution_id
            )
            if not authorized:
                return f"Permission '{perm}' is denied for tool '{tool.descriptor.name}'."

        # 3. Input request validation (schema check)
        # First check configuration_schema if defined
        schema = tool.descriptor.configuration_schema
        if schema:
            schema_err = self._validate_json_schema(request_data, schema)
            if schema_err:
                return f"Input validation failed against JSON schema: {schema_err}"

        # Then call tool custom validation hook
        is_valid, custom_err = tool.validate_request(request_data)
        if not is_valid:
            return custom_err or "Custom input request validation failed."

        return None

    def validate_post_execution(
        self,
        tool: Tool,
        result: ToolExecutionResult,
        elapsed_ms: float,
    ) -> str | None:
        """Validate result output, status, and execution duration.

        Returns
        -------
        error_message: str | None
            None if all validations pass, otherwise the error reason.
        """
        # 1. Check timeout threshold post-facto (in case timeouts didn't fire)
        limit_sec = tool.descriptor.timeout
        if elapsed_ms / 1000.0 > limit_sec:
            return f"Execution duration ({elapsed_ms/1000.0:.2f}s) exceeded limit of {limit_sec}s."

        # 2. Custom output validation hook
        if result.succeeded:
            is_valid, custom_err = tool.validate_response(result.output)
            if not is_valid:
                return custom_err or "Custom response output validation failed."

        return None

    def _validate_json_schema(self, data: Any, schema: dict[str, Any]) -> str | None:
        """Lightweight JSON Schema validator supporting required keys and parameter types."""
        if not isinstance(schema, dict):
            return None

        # Check type
        expected_type = schema.get("type")
        if expected_type == "object":
            if not isinstance(data, dict):
                return f"Expected object, got {type(data).__name__}"

            # Validate required properties
            required = schema.get("required", [])
            for req in required:
                if req not in data:
                    return f"Missing required property: '{req}'"

            # Validate property details recursively
            properties = schema.get("properties", {})
            for key, val in data.items():
                if key in properties:
                    prop_err = self._validate_json_schema(val, properties[key])
                    if prop_err:
                        return f"Property '{key}': {prop_err}"

        elif expected_type == "array":
            if not isinstance(data, list):
                return f"Expected array, got {type(data).__name__}"

            items_schema = schema.get("items")
            if items_schema:
                for idx, item in enumerate(data):
                    item_err = self._validate_json_schema(item, items_schema)
                    if item_err:
                        return f"Array index [{idx}]: {item_err}"

        elif expected_type == "string":
            if not isinstance(data, str):
                return f"Expected string, got {type(data).__name__}"

        elif expected_type in ("number", "integer"):
            if expected_type == "integer" and not isinstance(data, int):
                return f"Expected integer, got {type(data).__name__}"
            if not isinstance(data, (int, float)):
                return f"Expected number, got {type(data).__name__}"

        elif expected_type == "boolean":
            if not isinstance(data, bool):
                return f"Expected boolean, got {type(data).__name__}"

        return None
