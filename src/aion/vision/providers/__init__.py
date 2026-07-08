"""Vision providers — pluggable implementations of FrameProvider and detectors.

Exports:
    MockFrameProvider        — deterministic frame source for testing
    MockObjectDetector       — configurable mock object detector
    MockFaceDetector         — configurable mock face detector
    MockBodyDetector         — configurable mock body detector
    MockHandDetector         — configurable mock hand detector
    NullObjectDetector       — always-empty passthrough detector
    NullFaceDetector         — always-empty passthrough detector
    NullBodyDetector         — always-empty passthrough detector
    NullHandDetector         — always-empty passthrough detector
"""

from .mock import (
    MockBodyDetector,
    MockFaceDetector,
    MockFrameProvider,
    MockHandDetector,
    MockObjectDetector,
)
from .null import (
    NullBodyDetector,
    NullFaceDetector,
    NullHandDetector,
    NullObjectDetector,
)

__all__ = [
    "MockBodyDetector",
    "MockFaceDetector",
    "MockFrameProvider",
    "MockHandDetector",
    "MockObjectDetector",
    "NullBodyDetector",
    "NullFaceDetector",
    "NullHandDetector",
    "NullObjectDetector",
]
