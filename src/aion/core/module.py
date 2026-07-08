"""Module contracts used by the AION runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ModuleInfo:
    """Describes a runtime module."""

    name: str
    version: str
    description: str


@runtime_checkable
class LifecycleModule(Protocol):
    """Represents a module that can participate in the AION lifecycle."""

    info: ModuleInfo

    def start(self) -> None:
        """Start the module."""

    def stop(self) -> None:
        """Stop the module."""

    def status(self) -> str:
        """Return a human-readable module status."""
