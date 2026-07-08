"""Null (no-op) detectors for use when a detector is disabled or not configured."""

from __future__ import annotations

from ..models import (
    DetectedBody,
    DetectedFace,
    DetectedHand,
    DetectedObject,
    VideoFrame,
)


class NullObjectDetector:
    """Always returns an empty detection list."""

    @property
    def backend(self) -> str:
        return "null"

    @property
    def is_ready(self) -> bool:
        return True

    async def warmup(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def detect(self, frame: VideoFrame) -> list[DetectedObject]:
        return []


class NullFaceDetector:
    """Always returns an empty face detection list."""

    @property
    def backend(self) -> str:
        return "null"

    @property
    def is_ready(self) -> bool:
        return True

    async def warmup(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def detect(self, frame: VideoFrame) -> list[DetectedFace]:
        return []


class NullBodyDetector:
    """Always returns an empty body detection list."""

    @property
    def backend(self) -> str:
        return "null"

    @property
    def is_ready(self) -> bool:
        return True

    async def warmup(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def detect(self, frame: VideoFrame) -> list[DetectedBody]:
        return []


class NullHandDetector:
    """Always returns an empty hand detection list."""

    @property
    def backend(self) -> str:
        return "null"

    @property
    def is_ready(self) -> bool:
        return True

    async def warmup(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def detect(self, frame: VideoFrame) -> list[DetectedHand]:
        return []
