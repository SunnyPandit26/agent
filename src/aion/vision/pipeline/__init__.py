"""Frame pipeline — capture → preprocess → process → detect → publish.

The pipeline owns the async loop that continuously reads frames from a
FrameProvider and fans them through the configurable processing chain.
Frame dropping under load is supported via an asyncio.Queue with bounded
capacity and a configurable drop policy.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from ...core.event_bus import Event, EventBus, EventPriority
from ..camera import FrameProvider
from ..detectors import BodyDetector, FaceDetector, HandDetector, ObjectDetector
from ..events import VisionEventNames
from ..models import ProcessedFrame, VideoFrame
from ..processing import FrameProcessor


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Runtime configuration for the frame pipeline."""

    buffer_size: int = 10            # max frames held in the async queue
    drop_on_overflow: bool = True    # drop oldest frame when buffer is full
    enable_object_detection: bool = True
    enable_face_detection: bool = True
    enable_body_detection: bool = True
    enable_hand_detection: bool = True
    max_concurrent_detectors: int = 4


class FramePipeline:
    """Non-blocking async pipeline that drives the full vision processing chain.

    Architecture:
        capture_task  — reads frames from the FrameProvider into _frame_queue
        process_task  — drains _frame_queue, runs processors and detectors,
                        publishes events on EventBus

    Frames are dropped (oldest first) when the queue is full under heavy load
    so that the pipeline never blocks the capture task.
    """

    def __init__(
        self,
        *,
        provider: FrameProvider,
        processor: FrameProcessor,
        event_bus: EventBus,
        config: PipelineConfig | None = None,
        object_detector: ObjectDetector | None = None,
        face_detector: FaceDetector | None = None,
        body_detector: BodyDetector | None = None,
        hand_detector: HandDetector | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._provider = provider
        self._processor = processor
        self._event_bus = event_bus
        self._config = config or PipelineConfig()
        self._object_detector = object_detector
        self._face_detector = face_detector
        self._body_detector = body_detector
        self._hand_detector = hand_detector
        self._logger = logger or logging.getLogger(__name__)

        self._frame_queue: asyncio.Queue[VideoFrame] = asyncio.Queue(
            maxsize=self._config.buffer_size
        )
        self._capture_task: asyncio.Task[None] | None = None
        self._process_task: asyncio.Task[None] | None = None
        self._running = False
        self._frames_captured = 0
        self._frames_processed = 0
        self._frames_dropped = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def stats(self) -> dict[str, int]:
        return {
            "captured": self._frames_captured,
            "processed": self._frames_processed,
            "dropped": self._frames_dropped,
        }

    async def start(self, *, width: int = 640, height: int = 480, fps: float = 30.0) -> None:
        """Open the provider and start the capture + process tasks."""
        if self._running:
            return

        await self._provider.open(width=width, height=height, fps=fps)
        self._running = True
        self._capture_task = asyncio.create_task(
            self._capture_loop(), name="aion-vision-capture"
        )
        self._process_task = asyncio.create_task(
            self._process_loop(), name="aion-vision-process"
        )
        self._logger.info(
            "Vision pipeline started (w=%d h=%d fps=%.1f buffer=%d)",
            width,
            height,
            fps,
            self._config.buffer_size,
        )
        await self._publish(VisionEventNames.VISION_STARTED, {})

    async def stop(self) -> None:
        """Gracefully stop the pipeline and release the provider."""
        if not self._running:
            return
        self._running = False

        for task in (self._capture_task, self._process_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        await self._provider.close()
        self._logger.info(
            "Vision pipeline stopped — captured=%d processed=%d dropped=%d",
            self._frames_captured,
            self._frames_processed,
            self._frames_dropped,
        )
        await self._publish(VisionEventNames.VISION_STOPPED, self.stats)

    async def process_single_frame(self, frame: VideoFrame) -> ProcessedFrame:
        """Process a single frame outside the continuous pipeline loop.

        Useful for one-shot analysis or testing.
        """
        return await self._run_detectors(frame)

    # ------------------------------------------------------------------
    # Internal pipeline loops
    # ------------------------------------------------------------------

    async def _capture_loop(self) -> None:
        """Read frames from the provider and enqueue them for processing."""
        sequence = 0
        async for frame in await self._provider.frames():
            if not self._running:
                break
            self._frames_captured += 1
            # Stamp sequence number
            frame.metadata.sequence_number = sequence
            sequence += 1

            if self._frame_queue.full() and self._config.drop_on_overflow:
                try:
                    dropped = self._frame_queue.get_nowait()
                    self._frame_queue.task_done()
                    self._frames_dropped += 1
                    self._logger.debug(
                        "Frame dropped (buffer full) — id=%s", dropped.frame_id
                    )
                    await self._publish(
                        VisionEventNames.FRAME_DROPPED,
                        {"frame_id": str(dropped.frame_id)},
                        priority=EventPriority.LOW,
                    )
                except asyncio.QueueEmpty:
                    pass

            try:
                self._frame_queue.put_nowait(frame)
                await self._publish(
                    VisionEventNames.FRAME_CAPTURED,
                    {
                        "frame_id": str(frame.frame_id),
                        "camera_index": frame.metadata.camera_index,
                        "sequence": sequence,
                    },
                    priority=EventPriority.LOW,
                )
            except asyncio.QueueFull:
                self._frames_dropped += 1

    async def _process_loop(self) -> None:
        """Drain the frame queue, run the full processing chain, publish results."""
        while self._running or not self._frame_queue.empty():
            try:
                frame = await asyncio.wait_for(self._frame_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            try:
                result = self._processor.process(frame)
                processed = await self._run_detectors(result.frame)
                self._frames_processed += 1

                payload: dict[str, Any] = {
                    "frame_id": str(processed.frame_id),
                    "camera_index": processed.frame.metadata.camera_index,
                    "face_count": len(processed.faces),
                    "body_count": len(processed.bodies),
                    "hand_count": len(processed.hands),
                    "object_count": len(processed.objects),
                }
                await self._publish(VisionEventNames.FRAME_PROCESSED, payload)
                await self._publish_detections(processed)
            except Exception:
                self._logger.exception("Frame processing error")
                await self._publish(VisionEventNames.VISION_ERROR, {"stage": "process_loop"})
            finally:
                self._frame_queue.task_done()

    async def _run_detectors(self, frame: VideoFrame) -> ProcessedFrame:
        """Run all enabled detectors concurrently on the frame."""
        tasks: list[Any] = []

        if self._config.enable_object_detection and self._object_detector is not None:
            tasks.append(("objects", self._object_detector.detect(frame)))
        if self._config.enable_face_detection and self._face_detector is not None:
            tasks.append(("faces", self._face_detector.detect(frame)))
        if self._config.enable_body_detection and self._body_detector is not None:
            tasks.append(("bodies", self._body_detector.detect(frame)))
        if self._config.enable_hand_detection and self._hand_detector is not None:
            tasks.append(("hands", self._hand_detector.detect(frame)))

        processed = ProcessedFrame(frame=frame)

        if tasks:
            names = [n for n, _ in tasks]
            coros = [c for _, c in tasks]
            results = await asyncio.gather(*coros, return_exceptions=True)
            for name, result in zip(names, results, strict=False):
                if isinstance(result, Exception):
                    self._logger.error("Detector '%s' raised: %s", name, result)
                    continue
                if name == "objects":
                    processed.objects = result
                elif name == "faces":
                    processed.faces = result
                elif name == "bodies":
                    processed.bodies = result
                elif name == "hands":
                    processed.hands = result

        return processed

    async def _publish_detections(self, processed: ProcessedFrame) -> None:
        """Publish a dedicated event for each non-empty detection category."""
        fid = str(processed.frame_id)
        if processed.objects:
            await self._publish(
                VisionEventNames.OBJECT_DETECTED,
                {
                    "frame_id": fid,
                    "count": len(processed.objects),
                    "objects": [
                        {
                            "label": o.label,
                            "confidence": o.confidence,
                            "bbox": [o.bounding_box.x, o.bounding_box.y,
                                     o.bounding_box.width, o.bounding_box.height],
                        }
                        for o in processed.objects
                    ],
                },
            )
        if processed.faces:
            await self._publish(
                VisionEventNames.FACE_DETECTED,
                {
                    "frame_id": fid,
                    "count": len(processed.faces),
                    "faces": [
                        {
                            "track_id": f.track_id,
                            "confidence": f.confidence,
                            "bbox": [f.bounding_box.x, f.bounding_box.y,
                                     f.bounding_box.width, f.bounding_box.height],
                        }
                        for f in processed.faces
                    ],
                },
            )
        if processed.bodies:
            await self._publish(
                VisionEventNames.BODY_DETECTED,
                {
                    "frame_id": fid,
                    "count": len(processed.bodies),
                    "bodies": [
                        {
                            "track_id": b.track_id,
                            "confidence": b.confidence,
                            "keypoint_count": len(b.keypoints),
                        }
                        for b in processed.bodies
                    ],
                },
            )
        if processed.hands:
            await self._publish(
                VisionEventNames.HAND_DETECTED,
                {
                    "frame_id": fid,
                    "count": len(processed.hands),
                    "hands": [
                        {
                            "track_id": h.track_id,
                            "handedness": h.handedness,
                            "is_pinching": h.is_pinching,
                            "gesture": h.gesture_label,
                        }
                        for h in processed.hands
                    ],
                },
            )

    async def _publish(
        self,
        event_name: str,
        payload: dict,
        *,
        priority: EventPriority = EventPriority.NORMAL,
    ) -> None:
        try:
            await self._event_bus.publish(
                Event(name=event_name, payload=payload, source="vision.pipeline"),
                priority=priority,
            )
        except Exception:
            self._logger.exception("Failed to publish pipeline event %s", event_name)
