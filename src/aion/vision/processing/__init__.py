"""Frame processing operations for the AION vision pipeline.

All operations are pure-Python / stdlib; they work on raw bytes in a
lightweight way.  When a real cv2 / numpy dependency is available the
provider layer can override with accelerated implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ..models import ColorSpace, FrameMetadata, VideoFrame


# ---------------------------------------------------------------------------
# Operation result
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ProcessingResult:
    """Carries a processed frame and a record of applied operations."""

    frame: VideoFrame
    operations_applied: list[str]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Individual processing operations (strategy pattern)
# ---------------------------------------------------------------------------


class TimestampOperation:
    """Refresh the frame's capture timestamp to the current UTC time."""

    name = "timestamp"

    def apply(self, frame: VideoFrame) -> VideoFrame:
        new_meta = FrameMetadata(
            frame_id=frame.metadata.frame_id,
            camera_index=frame.metadata.camera_index,
            width=frame.metadata.width,
            height=frame.metadata.height,
            color_space=frame.metadata.color_space,
            fps=frame.metadata.fps,
            timestamp=datetime.now(timezone.utc),
            sequence_number=frame.metadata.sequence_number,
        )
        return VideoFrame(data=frame.data, metadata=new_meta)


class NormalizeOperation:
    """Record that pixel values should be scaled to [0, 1].

    Full normalization requires numpy; the operation records intent and
    delegates actual transformation to the accelerated provider layer.
    """

    name = "normalize"

    def apply(self, frame: VideoFrame) -> VideoFrame:
        # Normalization is a no-op at the pure-Python layer;
        # the accelerated layer handles the actual pixel transform.
        return frame


class GrayscaleOperation:
    """Convert the frame to grayscale (records intent for provider layer)."""

    name = "grayscale"

    def apply(self, frame: VideoFrame) -> VideoFrame:
        new_meta = FrameMetadata(
            frame_id=frame.metadata.frame_id,
            camera_index=frame.metadata.camera_index,
            width=frame.metadata.width,
            height=frame.metadata.height,
            color_space=ColorSpace.GRAYSCALE,
            fps=frame.metadata.fps,
            timestamp=frame.metadata.timestamp,
            sequence_number=frame.metadata.sequence_number,
        )
        return VideoFrame(data=frame.data, metadata=new_meta)


class BGRToRGBOperation:
    """Swap BGR channel order to RGB."""

    name = "bgr_to_rgb"

    def apply(self, frame: VideoFrame) -> VideoFrame:
        if frame.metadata.color_space != ColorSpace.BGR:
            return frame
        # Perform channel swap on raw bytes (W*H pixels, 3 channels each)
        data = bytearray(frame.data)
        for i in range(0, len(data), 3):
            data[i], data[i + 2] = data[i + 2], data[i]
        new_meta = FrameMetadata(
            frame_id=frame.metadata.frame_id,
            camera_index=frame.metadata.camera_index,
            width=frame.metadata.width,
            height=frame.metadata.height,
            color_space=ColorSpace.RGB,
            fps=frame.metadata.fps,
            timestamp=frame.metadata.timestamp,
            sequence_number=frame.metadata.sequence_number,
        )
        return VideoFrame(data=bytes(data), metadata=new_meta)


class ResizeOperation:
    """Record resize intent (actual resizing requires cv2 / PIL in provider)."""

    name = "resize"

    def __init__(self, width: int, height: int) -> None:
        self.target_width = width
        self.target_height = height

    def apply(self, frame: VideoFrame) -> VideoFrame:
        # The metadata is updated; pixel resizing happens in the accelerated layer.
        new_meta = FrameMetadata(
            frame_id=frame.metadata.frame_id,
            camera_index=frame.metadata.camera_index,
            width=self.target_width,
            height=self.target_height,
            color_space=frame.metadata.color_space,
            fps=frame.metadata.fps,
            timestamp=frame.metadata.timestamp,
            sequence_number=frame.metadata.sequence_number,
        )
        return VideoFrame(data=frame.data, metadata=new_meta)


class CropOperation:
    """Record crop region intent (accelerated in provider layer)."""

    name = "crop"

    def __init__(self, x: int, y: int, width: int, height: int) -> None:
        self.x = x
        self.y = y
        self.crop_width = width
        self.crop_height = height

    def apply(self, frame: VideoFrame) -> VideoFrame:
        new_meta = FrameMetadata(
            frame_id=frame.metadata.frame_id,
            camera_index=frame.metadata.camera_index,
            width=self.crop_width,
            height=self.crop_height,
            color_space=frame.metadata.color_space,
            fps=frame.metadata.fps,
            timestamp=frame.metadata.timestamp,
            sequence_number=frame.metadata.sequence_number,
        )
        return VideoFrame(data=frame.data, metadata=new_meta)


class RotateOperation:
    """Record rotation angle (0, 90, 180, 270) in degrees."""

    name = "rotate"

    def __init__(self, degrees: int) -> None:
        if degrees not in (0, 90, 180, 270):
            raise ValueError(f"Unsupported rotation angle: {degrees}")
        self.degrees = degrees

    def apply(self, frame: VideoFrame) -> VideoFrame:
        # Swap dimensions for 90/270 degree rotations
        if self.degrees in (90, 270):
            new_meta = FrameMetadata(
                frame_id=frame.metadata.frame_id,
                camera_index=frame.metadata.camera_index,
                width=frame.metadata.height,
                height=frame.metadata.width,
                color_space=frame.metadata.color_space,
                fps=frame.metadata.fps,
                timestamp=frame.metadata.timestamp,
                sequence_number=frame.metadata.sequence_number,
            )
            return VideoFrame(data=frame.data, metadata=new_meta)
        return frame


# ---------------------------------------------------------------------------
# Frame Processor
# ---------------------------------------------------------------------------


_OPERATION_MAP: dict[str, type] = {
    "timestamp": TimestampOperation,
    "normalize": NormalizeOperation,
    "grayscale": GrayscaleOperation,
    "bgr_to_rgb": BGRToRGBOperation,
}


class FrameProcessor:
    """Applies a configurable sequence of operations to a VideoFrame.

    The processor is constructed with a list of operation names (strings) or
    pre-built operation instances.  This makes the pipeline fully
    configuration-driven without any hardcoded behaviour.
    """

    def __init__(self, operations: list[Any] | None = None) -> None:
        self._operations: list[Any] = []
        for op in (operations or []):
            if isinstance(op, str):
                op_cls = _OPERATION_MAP.get(op)
                if op_cls is None:
                    raise ValueError(f"Unknown operation: {op!r}")
                self._operations.append(op_cls())
            else:
                self._operations.append(op)

    def add_operation(self, operation: Any) -> None:
        self._operations.append(operation)

    def process(self, frame: VideoFrame) -> ProcessingResult:
        """Apply all registered operations in order and return the result."""
        current = frame
        applied: list[str] = []
        for op in self._operations:
            current = op.apply(current)
            applied.append(op.name)
        return ProcessingResult(frame=current, operations_applied=applied, metadata={})
