"""Domain models for the AION vision engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ColorSpace(str, Enum):
    """Supported frame color-space encodings."""

    RGB = "rgb"
    BGR = "bgr"
    GRAYSCALE = "grayscale"


class CameraBackend(str, Enum):
    """Camera capture backends."""

    AUTO = "auto"
    V4L2 = "v4l2"
    DSHOW = "dshow"
    AVFOUNDATION = "avfoundation"
    MOCK = "mock"


class DetectorBackend(str, Enum):
    """Object detection backends."""

    OPENCV = "opencv"
    MEDIAPIPE = "mediapipe"
    YOLO = "yolo"
    ONNX = "onnx"
    TENSORRT = "tensorrt"
    MOCK = "mock"


# ---------------------------------------------------------------------------
# Frame models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FrameMetadata:
    """Metadata attached to each captured frame."""

    frame_id: UUID = field(default_factory=uuid4)
    camera_index: int = 0
    width: int = 640
    height: int = 480
    color_space: ColorSpace = ColorSpace.BGR
    fps: float = 30.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sequence_number: int = 0


@dataclass(slots=True)
class VideoFrame:
    """A single video frame with pixel data and metadata."""

    data: bytes  # raw pixel bytes (no numpy dependency at model layer)
    metadata: FrameMetadata = field(default_factory=FrameMetadata)

    @property
    def frame_id(self) -> UUID:
        return self.metadata.frame_id

    @property
    def width(self) -> int:
        return self.metadata.width

    @property
    def height(self) -> int:
        return self.metadata.height

    @property
    def color_space(self) -> ColorSpace:
        return self.metadata.color_space


# ---------------------------------------------------------------------------
# Camera models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CameraDevice:
    """Represents a physical or virtual camera device."""

    index: int
    name: str
    backend: CameraBackend = CameraBackend.AUTO
    is_available: bool = True


@dataclass(frozen=True, slots=True)
class CameraCapabilities:
    """Reports what resolutions and frame-rates a camera supports."""

    camera_index: int
    supported_widths: tuple[int, ...] = (320, 640, 1280, 1920)
    supported_heights: tuple[int, ...] = (240, 480, 720, 1080)
    supported_fps: tuple[float, ...] = (15.0, 30.0, 60.0)
    max_width: int = 1920
    max_height: int = 1080


# ---------------------------------------------------------------------------
# Detection result models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned rectangle in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


@dataclass(frozen=True, slots=True)
class DetectedObject:
    """A single detected object from a frame."""

    detection_id: UUID = field(default_factory=uuid4)
    label: str = "object"
    confidence: float = 1.0
    bounding_box: BoundingBox = field(default_factory=lambda: BoundingBox(0, 0, 0, 0))
    class_id: int = -1
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """A single detected face with optional tracking identity."""

    detection_id: UUID = field(default_factory=uuid4)
    confidence: float = 1.0
    bounding_box: BoundingBox = field(default_factory=lambda: BoundingBox(0, 0, 0, 0))
    track_id: int | None = None
    landmarks: dict[str, tuple[int, int]] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DetectedBody:
    """A single detected human body with optional pose keypoints."""

    detection_id: UUID = field(default_factory=uuid4)
    confidence: float = 1.0
    bounding_box: BoundingBox = field(default_factory=lambda: BoundingBox(0, 0, 0, 0))
    track_id: int | None = None
    keypoints: dict[str, tuple[int, int, float]] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DetectedHand:
    """A single detected hand with landmarks for gesture analysis."""

    detection_id: UUID = field(default_factory=uuid4)
    confidence: float = 1.0
    bounding_box: BoundingBox = field(default_factory=lambda: BoundingBox(0, 0, 0, 0))
    track_id: int | None = None
    handedness: str = "unknown"  # "left" | "right" | "unknown"
    landmarks: dict[str, tuple[int, int, float]] = field(default_factory=dict)
    is_pinching: bool = False
    gesture_label: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Processing result models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ProcessedFrame:
    """A frame that has passed through the full processing pipeline."""

    frame: VideoFrame
    objects: list[DetectedObject] = field(default_factory=list)
    faces: list[DetectedFace] = field(default_factory=list)
    bodies: list[DetectedBody] = field(default_factory=list)
    hands: list[DetectedHand] = field(default_factory=list)
    processing_metadata: dict[str, Any] = field(default_factory=dict)
    processed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def frame_id(self) -> UUID:
        return self.frame.frame_id

    @property
    def has_detections(self) -> bool:
        return bool(self.objects or self.faces or self.bodies or self.hands)


# ---------------------------------------------------------------------------
# Pipeline and capture models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CaptureRequest:
    """Parameters for a one-shot or continuous capture operation."""

    camera_index: int = 0
    width: int = 640
    height: int = 480
    fps: float = 30.0
    color_space: ColorSpace = ColorSpace.BGR


@dataclass(frozen=True, slots=True)
class VisionTurnResult:
    """Summary result returned after processing a single vision turn."""

    processed_frame: ProcessedFrame
    camera_index: int = 0
    duration_ms: float = 0.0
    frame_dropped: bool = False
