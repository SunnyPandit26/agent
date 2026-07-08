"""Event name constants for the AION vision engine."""

from __future__ import annotations


class VisionEventNames:
    """Canonical event name strings published by the vision engine."""

    # Camera lifecycle
    CAMERA_CONNECTED: str = "vision.camera.connected"
    CAMERA_DISCONNECTED: str = "vision.camera.disconnected"
    CAMERA_SWITCHED: str = "vision.camera.switched"
    CAMERA_ERROR: str = "vision.camera.error"

    # Frame lifecycle
    FRAME_CAPTURED: str = "vision.frame.captured"
    FRAME_PROCESSED: str = "vision.frame.processed"
    FRAME_DROPPED: str = "vision.frame.dropped"

    # Detection results
    OBJECT_DETECTED: str = "vision.detection.object"
    FACE_DETECTED: str = "vision.detection.face"
    BODY_DETECTED: str = "vision.detection.body"
    HAND_DETECTED: str = "vision.detection.hand"

    # Engine lifecycle
    VISION_STARTED: str = "vision.engine.started"
    VISION_STOPPED: str = "vision.engine.stopped"
    VISION_ERROR: str = "vision.engine.error"
