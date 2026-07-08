"""Event name constants for the AION gesture engine."""

from __future__ import annotations


class GestureEventNames:
    """Canonical event name strings published by the gesture engine."""

    # Gesture lifecycle
    GESTURE_DETECTED: str = "gesture.detected"
    GESTURE_STARTED: str = "gesture.started"
    GESTURE_UPDATED: str = "gesture.updated"
    GESTURE_ENDED: str = "gesture.ended"
    GESTURE_CANCELLED: str = "gesture.cancelled"
    GESTURE_CONFIDENCE: str = "gesture.confidence"
    GESTURE_ERROR: str = "gesture.error"

    # Action mapping
    ACTION_TRIGGERED: str = "gesture.action.triggered"

    # Custom gesture recording
    CUSTOM_GESTURE_RECORDED: str = "gesture.custom.recorded"
    CUSTOM_GESTURE_MATCHED: str = "gesture.custom.matched"

    # Engine lifecycle
    GESTURE_ENGINE_STARTED: str = "gesture.engine.started"
    GESTURE_ENGINE_STOPPED: str = "gesture.engine.stopped"
