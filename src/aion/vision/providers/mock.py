"""Mock vision providers for testing and development.

MockFrameProvider generates synthetic frames from a configurable sequence.
Mock detectors return pre-configured detection results.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from ..models import (
    CameraCapabilities,
    DetectedBody,
    DetectedFace,
    DetectedHand,
    DetectedObject,
    FrameMetadata,
    VideoFrame,
)


# ---------------------------------------------------------------------------
# Mock Frame Provider
# ---------------------------------------------------------------------------


class MockFrameProvider:
    """Deterministic frame provider for unit tests.

    Yields frames from a pre-loaded sequence; repeats if *loop* is True.
    If no frames are provided it generates a minimal synthetic sequence.
    """

    def __init__(
        self,
        frames: list[VideoFrame] | None = None,
        *,
        camera_index: int = 0,
        loop: bool = False,
        frame_delay_seconds: float = 0.0,
    ) -> None:
        self._frames = frames or self._make_default_frames(camera_index)
        self._camera_index = camera_index
        self._loop = loop
        self._frame_delay = frame_delay_seconds
        self._open = False
        self._width = 640
        self._height = 480
        self._fps = 30.0

    # FrameProvider protocol implementation
    @property
    def camera_index(self) -> int:
        return self._camera_index

    @property
    def is_open(self) -> bool:
        return self._open

    async def open(self, *, width: int, height: int, fps: float) -> None:
        self._width = width
        self._height = height
        self._fps = fps
        self._open = True

    async def close(self) -> None:
        self._open = False

    async def read_frame(self) -> VideoFrame | None:
        if not self._open or not self._frames:
            return None
        frame = self._frames[0]
        self._frames = self._frames[1:]
        return frame

    async def frames(self) -> AsyncIterator[VideoFrame]:
        return self._frame_generator()

    async def _frame_generator(self) -> AsyncIterator[VideoFrame]:
        source = list(self._frames)
        while True:
            for frame in source:
                if not self._open:
                    return
                if self._frame_delay > 0:
                    await asyncio.sleep(self._frame_delay)
                yield frame
            if not self._loop:
                break

    def capabilities(self) -> CameraCapabilities:
        return CameraCapabilities(camera_index=self._camera_index)

    # ------------------------------------------------------------------

    @staticmethod
    def _make_default_frames(camera_index: int) -> list[VideoFrame]:
        """Generate three synthetic BGR frames (black, mid-grey, white)."""
        frames = []
        for value in (0, 128, 255):
            data = bytes([value, value, value] * (640 * 480))
            meta = FrameMetadata(camera_index=camera_index, width=640, height=480)
            frames.append(VideoFrame(data=data, metadata=meta))
        return frames


# ---------------------------------------------------------------------------
# Mock Detectors
# ---------------------------------------------------------------------------


class MockObjectDetector:
    """Returns a configurable list of objects for every frame."""

    def __init__(self, results: list[DetectedObject] | None = None) -> None:
        self._results = results or []
        self._ready = False

    @property
    def backend(self) -> str:
        return "mock"

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def warmup(self) -> None:
        self._ready = True

    async def shutdown(self) -> None:
        self._ready = False

    async def detect(self, frame: VideoFrame) -> list[DetectedObject]:
        return list(self._results)


class MockFaceDetector:
    """Returns a configurable list of faces for every frame."""

    def __init__(self, results: list[DetectedFace] | None = None) -> None:
        self._results = results or []
        self._ready = False

    @property
    def backend(self) -> str:
        return "mock"

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def warmup(self) -> None:
        self._ready = True

    async def shutdown(self) -> None:
        self._ready = False

    async def detect(self, frame: VideoFrame) -> list[DetectedFace]:
        return list(self._results)


class MockBodyDetector:
    """Returns a configurable list of bodies for every frame."""

    def __init__(self, results: list[DetectedBody] | None = None) -> None:
        self._results = results or []
        self._ready = False

    @property
    def backend(self) -> str:
        return "mock"

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def warmup(self) -> None:
        self._ready = True

    async def shutdown(self) -> None:
        self._ready = False

    async def detect(self, frame: VideoFrame) -> list[DetectedBody]:
        return list(self._results)


class MockHandDetector:
    """Returns a configurable list of hands for every frame."""

    def __init__(self, results: list[DetectedHand] | None = None) -> None:
        self._results = results or []
        self._ready = False

    @property
    def backend(self) -> str:
        return "mock"

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def warmup(self) -> None:
        self._ready = True

    async def shutdown(self) -> None:
        self._ready = False

    async def detect(self, frame: VideoFrame) -> list[DetectedHand]:
        return list(self._results)
