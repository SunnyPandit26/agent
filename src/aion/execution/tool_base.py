"""Abstract interface for all system and plugin tools under the Universal Tool Execution Framework."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from uuid import UUID

from .tool_models import ToolDescriptor, ToolExecutionContext, ToolExecutionResult


class Tool(ABC):
    """The universal tool interface that every component must implement.

    This ensures that modules such as Browser, Desktop, Files, Terminal, Vision,
    and external plugins can register themselves dynamically and run safely.
    """

    def __init__(self, descriptor: ToolDescriptor) -> None:
        self.descriptor = descriptor

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize any external resources, platform requirements, or backend drivers."""
        pass

    @abstractmethod
    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        """Execute the tool's core logic using the parameters in the context.

        Must respect the context.cancellation_token and handle errors gracefully.
        """
        pass

    @abstractmethod
    async def cancel(self, execution_id: UUID) -> None:
        """Trigger immediate cancellation of an active task execution."""
        pass

    @abstractmethod
    async def cleanup(self) -> None:
        """Clean up resources, close network connections, or shutdown handles."""
        pass

    @abstractmethod
    async def health_check(self) -> tuple[bool, str]:
        """Perform a diagnosis of the tool backend and dependencies.

        Returns
        -------
        (is_healthy, status_details)
        """
        pass

    @abstractmethod
    def validate_request(self, request_data: Any) -> tuple[bool, str | None]:
        """Verify request inputs against expectations or schemas.

        Returns
        -------
        (is_valid, validation_error)
        """
        pass

    @abstractmethod
    def validate_response(self, response_data: Any) -> tuple[bool, str | None]:
        """Verify tool execution outputs before returning them to the caller.

        Returns
        -------
        (is_valid, validation_error)
        """
        pass
