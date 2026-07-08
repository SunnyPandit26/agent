"""Vision package for AION — public API surface."""

from .events import VisionEventNames
from .models import (
    BoundingBox,
    CameraBackend,
    CameraCapabilities,
    CameraDevice,
    CaptureRequest,
    ColorSpace,
    DetectedBody,
    DetectedFace,
    DetectedHand,
    DetectedObject,
    DetectorBackend,
    FrameMetadata,
    ProcessedFrame,
    VideoFrame,
    VisionTurnResult,
)
from .module import VisionModule, build_vision_module
from .services import (
    CameraSettings,
    DetectionSettings,
    PipelineSettings,
    VisionEngine,
    VisionSettings,
)

__all__ = [
    # Events
    "VisionEventNames",
    # Models
    "BoundingBox",
    "CameraBackend",
    "CameraCapabilities",
    "CameraDevice",
    "CaptureRequest",
    "ColorSpace",
    "DetectedBody",
    "DetectedFace",
    "DetectedHand",
    "DetectedObject",
    "DetectorBackend",
    "FrameMetadata",
    "ProcessedFrame",
    "VideoFrame",
    "VisionTurnResult",
    # Services
    "CameraSettings",
    "DetectionSettings",
    "PipelineSettings",
    "VisionEngine",
    "VisionSettings",
    # Module
    "VisionModule",
    "build_vision_module",
]
