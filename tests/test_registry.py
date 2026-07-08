"""Tests for the module registry."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from aion.core.module import ModuleInfo
from aion.core.registry import ModuleRegistry


@dataclass
class DummyModule:
    """Minimal lifecycle module used for registry tests."""

    info: ModuleInfo

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def status(self) -> str:
        return "ready"


def test_registry_registers_and_returns_modules() -> None:
    """Registered modules should be retrievable by name."""

    registry = ModuleRegistry()
    module = DummyModule(info=ModuleInfo(name="brain", version="0.1", description="Brain"))
    registry.register(module)

    assert registry.get("brain") is module
    assert registry.names() == ["brain"]


def test_registry_rejects_duplicate_module_names() -> None:
    """The registry should guard against duplicate names."""

    registry = ModuleRegistry()
    module = DummyModule(info=ModuleInfo(name="memory", version="0.1", description="Memory"))
    registry.register(module)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(module)
