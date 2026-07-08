"""Tests for the application bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

from aion.app import AionApp
from aion.core.module import ModuleInfo


@dataclass
class DummyModule:
    """Simple module used to prove lifecycle dispatch."""

    started: bool = False
    stopped: bool = False

    @property
    def info(self) -> ModuleInfo:
        return ModuleInfo(name="dummy", version="0.1", description="Dummy")

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def status(self) -> str:
        return "ready"


def test_app_starts_registered_modules() -> None:
    """Application lifecycle should forward to registered modules."""

    app = AionApp()
    module = DummyModule()
    app.register_module(module)

    app.start()
    app.stop()

    assert module.started is True
    assert module.stopped is True
