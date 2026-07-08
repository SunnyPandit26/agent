"""Safety configuration and execution modes for the Operating System Control Layer."""

from __future__ import annotations

from typing import Any, Callable


class SafetyPolicy:
    """Manages dry-run, simulation, and manual confirmation rules for OS operations."""

    def __init__(
        self,
        dry_run: bool = False,
        simulation: bool = False,
        confirmation_hook: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.dry_run = dry_run
        self.simulation = simulation
        self.confirmation_hook = confirmation_hook

    def should_execute(self, operation: str, params: dict[str, Any]) -> bool:
        """Evaluate if an operation is authorized to run under current safety policies.

        Returns False if running in Dry Run, or if confirmation hook fails.
        """
        if self.dry_run:
            return False

        if self.confirmation_hook:
            return self.confirmation_hook(operation, params)

        return True
