"""Gesture module factory for AION.

Mirrors the voice/vision module pattern exactly:
build_gesture_module() is the single entry-point that wires all
dependencies and returns a GestureModule.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..config.settings import GestureSettings
from ..core.event_bus import EventBus
from ..core.module import ModuleInfo
from .services.engine import GestureEngine


@dataclass(slots=True)
class GestureModule:
    """Lifecycle wrapper for the gesture engine — mirrors VisionModule pattern."""

    engine: GestureEngine
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(
            name="gesture",
            version="0.1.0",
            description="AION gesture recognition engine",
        )
    )
    _running: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def status(self) -> str:
        return "running" if self._running else "stopped"


def build_gesture_module(
    *,
    event_bus: EventBus,
    settings: GestureSettings | None = None,
    logger: logging.Logger | None = None,
) -> GestureModule:
    """Build the production gesture module.

    All internal components are created here using the provided settings.
    No external libraries are required — the engine operates on
    DetectedHand objects from the Vision Engine.
    """
    resolved_settings = settings or GestureSettings()
    resolved_logger = logger or logging.getLogger("aion.gesture")

    engine = GestureEngine(
        settings=resolved_settings,
        event_bus=event_bus,
        logger=resolved_logger,
    )
    return GestureModule(engine=engine)
