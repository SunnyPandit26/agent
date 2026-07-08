"""Vision module factory for AION.

Mirrors the voice module pattern: build_vision_module() is the single
entry-point that wires all dependencies and returns a VisionModule.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..core.event_bus import EventBus
from ..core.module import ModuleInfo
from .camera import FrameProvider
from .camera.manager import CameraManager
from .detectors import BodyDetector, FaceDetector, HandDetector, ObjectDetector
from .models import CameraBackend
from .providers import (
    MockFrameProvider,
    NullBodyDetector,
    NullFaceDetector,
    NullHandDetector,
    NullObjectDetector,
)
from .services import VisionEngine, VisionSettings


# ---------------------------------------------------------------------------
# Module wrapper
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class VisionModule:
    """Lifecycle wrapper for the vision engine — mirrors BrainModule."""

    engine: VisionEngine
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(
            name="vision",
            version="0.1.0",
            description="AION vision engine",
        )
    )
    _running: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def status(self) -> str:
        return "running" if self._running else "stopped"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_vision_module(
    *,
    event_bus: EventBus,
    settings: VisionSettings | None = None,
    provider: FrameProvider | None = None,
    object_detector: ObjectDetector | None = None,
    face_detector: FaceDetector | None = None,
    body_detector: BodyDetector | None = None,
    hand_detector: HandDetector | None = None,
    logger: logging.Logger | None = None,
) -> VisionModule:
    """Build the default production vision module with injectable providers.

    If no *provider* is given a MockFrameProvider is used so the module can
    be registered without a physical camera present (useful in CI / headless).
    Real camera integration is achieved by passing a hardware FrameProvider.
    """
    resolved_settings = settings or VisionSettings()
    resolved_logger = logger or logging.getLogger("aion.vision")

    camera_manager = CameraManager(
        event_bus=event_bus,
        backend=CameraBackend(resolved_settings.camera.backend),
        poll_interval_seconds=resolved_settings.camera.hotplug_poll_interval_seconds,
        logger=resolved_logger,
    )

    resolved_provider: FrameProvider = provider or MockFrameProvider(
        camera_index=resolved_settings.camera.index,
        loop=True,
    )

    engine = VisionEngine(
        settings=resolved_settings,
        event_bus=event_bus,
        provider=resolved_provider,
        camera_manager=camera_manager,
        object_detector=object_detector or NullObjectDetector(),
        face_detector=face_detector or NullFaceDetector(),
        body_detector=body_detector or NullBodyDetector(),
        hand_detector=hand_detector or NullHandDetector(),
        logger=resolved_logger,
    )

    return VisionModule(engine=engine)
