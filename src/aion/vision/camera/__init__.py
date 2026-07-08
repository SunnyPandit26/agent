"""Camera capture protocol and frame provider abstraction for AION."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from ..models import CameraCapabilities, VideoFrame


@runtime_checkable
class FrameProvider(Protocol):
    """Abstraction over any frame source (hardware camera, file, mock)."""

    @property
    def camera_index(self) -> int:
        """Index of the camera device this provider wraps."""
        ...

    @property
    def is_open(self) -> bool:
        """Return True when the capture device is open and ready."""
        ...

    async def open(self, *, width: int, height: int, fps: float) -> None:
        """Open the capture device with the requested parameters."""
        ...

    async def close(self) -> None:
        """Release the capture device and free resources."""
        ...

    async def read_frame(self) -> VideoFrame | None:
        """Read and return the next frame, or None if no frame is available."""
        ...

    async def frames(self) -> AsyncIterator[VideoFrame]:
        """Async-iterate over frames until the device is closed."""
        ...

    def capabilities(self) -> CameraCapabilities:
        """Return the capabilities reported by this device."""
        ...
