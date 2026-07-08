"""Vision Engine service — orchestrates camera, pipeline, and detectors."""

from __future__ import annotations

import logging

from ...core.event_bus import EventBus
from ..camera import FrameProvider
from ..camera.manager import CameraManager
from ..detectors import BodyDetector, FaceDetector, HandDetector, ObjectDetector
from ..models import ProcessedFrame, VideoFrame
from ..pipeline import FramePipeline, PipelineConfig
from ..processing import FrameProcessor
from .settings import VisionSettings


class VisionEngine:
    """High-level service that wires camera, pipeline and detectors together.

    Callers interact only with this class; the individual components are
    implementation details injected via the constructor.
    """

    def __init__(
        self,
        *,
        settings: VisionSettings,
        event_bus: EventBus,
        provider: FrameProvider,
        camera_manager: CameraManager,
        object_detector: ObjectDetector | None = None,
        face_detector: FaceDetector | None = None,
        body_detector: BodyDetector | None = None,
        hand_detector: HandDetector | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._event_bus = event_bus
        self._camera_manager = camera_manager
        self._logger = logger or logging.getLogger(__name__)

        processor = FrameProcessor(
            operations=list(settings.pipeline.processing_operations)
        )
        pipeline_config = PipelineConfig(
            buffer_size=settings.pipeline.buffer_size,
            drop_on_overflow=settings.pipeline.drop_on_overflow,
            enable_object_detection=settings.pipeline.enable_object_detection,
            enable_face_detection=settings.pipeline.enable_face_detection,
            enable_body_detection=settings.pipeline.enable_body_detection,
            enable_hand_detection=settings.pipeline.enable_hand_detection,
        )
        self._pipeline = FramePipeline(
            provider=provider,
            processor=processor,
            event_bus=event_bus,
            config=pipeline_config,
            object_detector=object_detector,
            face_detector=face_detector,
            body_detector=body_detector,
            hand_detector=hand_detector,
            logger=self._logger,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._pipeline.is_running

    @property
    def pipeline_stats(self) -> dict[str, int]:
        return self._pipeline.stats

    async def start(self) -> None:
        """Start hot-plug monitoring and the frame pipeline."""
        cam = self._settings.camera
        await self._camera_manager.start_hotplug_monitor()
        await self._pipeline.start(width=cam.width, height=cam.height, fps=cam.fps)
        self._logger.info("VisionEngine started")

    async def stop(self) -> None:
        """Stop the pipeline and tear down the camera manager."""
        await self._pipeline.stop()
        await self._camera_manager.stop_hotplug_monitor()
        self._logger.info("VisionEngine stopped")

    async def process_frame(self, frame: VideoFrame) -> ProcessedFrame:
        """Process a single frame through the detector chain (out-of-band)."""
        return await self._pipeline.process_single_frame(frame)

    async def switch_camera(self, index: int) -> bool:
        """Delegate camera switch to the camera manager."""
        return await self._camera_manager.switch_camera(index)
