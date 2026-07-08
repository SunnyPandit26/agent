"""Abstract detector protocols for the AION vision engine.

Each detector follows the same Protocol contract so the pipeline can work with
any backend (YOLO, MediaPipe, OpenCV, ONNX, TensorRT) without coupling.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import (
    DetectedBody,
    DetectedFace,
    DetectedHand,
    DetectedObject,
    VideoFrame,
)


@runtime_checkable
class ObjectDetector(Protocol):
    """Abstract contract for all object detectors."""

    async def detect(self, frame: VideoFrame) -> list[DetectedObject]:
        """Run detection and return zero or more detected objects."""
        ...

    async def warmup(self) -> None:
        """Pre-load model weights / warm the inference engine. No-op if not needed."""
        ...

    async def shutdown(self) -> None:
        """Release model resources cleanly."""
        ...

    @property
    def backend(self) -> str:
        """Human-readable backend identifier (e.g. 'opencv', 'yolo')."""
        ...

    @property
    def is_ready(self) -> bool:
        """Return True when the detector is initialised and ready to infer."""
        ...


@runtime_checkable
class FaceDetector(Protocol):
    """Abstract contract for face detectors."""

    async def detect(self, frame: VideoFrame) -> list[DetectedFace]:
        """Detect faces in the frame and return results with bounding boxes."""
        ...

    async def warmup(self) -> None: ...

    async def shutdown(self) -> None: ...

    @property
    def backend(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...


@runtime_checkable
class BodyDetector(Protocol):
    """Abstract contract for human-body / pose detectors."""

    async def detect(self, frame: VideoFrame) -> list[DetectedBody]:
        """Detect human bodies and optionally populate keypoints."""
        ...

    async def warmup(self) -> None: ...

    async def shutdown(self) -> None: ...

    @property
    def backend(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...


@runtime_checkable
class HandDetector(Protocol):
    """Abstract contract for hand / gesture detectors."""

    async def detect(self, frame: VideoFrame) -> list[DetectedHand]:
        """Detect hands and populate landmarks for gesture analysis."""
        ...

    async def warmup(self) -> None: ...

    async def shutdown(self) -> None: ...

    @property
    def backend(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...
