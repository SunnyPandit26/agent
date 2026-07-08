"""Tracks and propagates cancellation signals for executions."""

from __future__ import annotations

from uuid import UUID

from .tool_models import CancellationToken


class CancellationManager:
    """Manages creation, access, and signaling of cancellation tokens for active task executions."""

    def __init__(self) -> None:
        self._tokens: dict[UUID, CancellationToken] = {}

    def get_token(self, execution_id: UUID) -> CancellationToken:
        """Retrieve or construct a CancellationToken for an execution ID."""
        if execution_id not in self._tokens:
            self._tokens[execution_id] = CancellationToken()
        return self._tokens[execution_id]

    async def cancel(self, execution_id: UUID) -> None:
        """Signal cancellation for the given execution ID."""
        if execution_id in self._tokens:
            self._tokens[execution_id].cancel()

    def is_cancelled(self, execution_id: UUID) -> bool:
        """Check if the cancellation has been requested for the execution ID."""
        if execution_id in self._tokens:
            return self._tokens[execution_id].is_cancelled
        return False

    def cleanup(self, execution_id: UUID) -> None:
        """Discard the token after execution terminates to free memory."""
        self._tokens.pop(execution_id, None)
