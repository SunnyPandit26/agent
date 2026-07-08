"""Tracking layer — identity assignment across frames.

The tracking package provides a simple protocol for associating detections
across frames with stable IDs.  Concrete implementations (SORT, DeepSORT,
ByteTrack, etc.) can be plugged in without changing the pipeline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from uuid import UUID

from ..models import DetectedFace, DetectedObject


@runtime_checkable
class ObjectTracker(Protocol):
    """Assign stable track IDs to detected objects across frames."""

    def update(
        self,
        detections: list[DetectedObject],
        frame_id: UUID,
    ) -> list[DetectedObject]:
        """Assign / update track IDs and return annotated detections."""
        ...

    def reset(self) -> None:
        """Clear all tracked identities."""
        ...


@runtime_checkable
class FaceTracker(Protocol):
    """Assign stable track IDs to detected faces across frames."""

    def update(
        self,
        detections: list[DetectedFace],
        frame_id: UUID,
    ) -> list[DetectedFace]:
        """Assign / update track IDs and return annotated detections."""
        ...

    def reset(self) -> None:
        """Clear all tracked identities."""
        ...


class NullObjectTracker:
    """Passthrough tracker — no cross-frame identity, each detection is new."""

    def update(self, detections: list[DetectedObject], frame_id: UUID) -> list[DetectedObject]:
        return detections

    def reset(self) -> None:
        pass


class NullFaceTracker:
    """Passthrough tracker for faces."""

    def update(self, detections: list[DetectedFace], frame_id: UUID) -> list[DetectedFace]:
        return detections

    def reset(self) -> None:
        pass
