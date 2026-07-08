"""Gesture recognition package for AION — public API surface."""

from .events import GestureEventNames
from .models import (
    ActionMapping,
    ActionTrigger,
    CustomGestureTemplate,
    DynamicGesture,
    DynamicGestureResult,
    GestureFrameWindow,
    GesturePhase,
    HandSide,
    HandState,
    LANDMARK_NAMES,
    Landmark,
    StaticGesture,
    StaticGestureResult,
)
from .module import GestureModule, build_gesture_module
from .services import (
    GestureActionSettings,
    GestureDynamicSettings,
    GestureEngine,
    GestureSettings,
    GestureStaticSettings,
    GestureTrackingSettings,
)

__all__ = [
    # Events
    "GestureEventNames",
    # Models
    "ActionMapping",
    "ActionTrigger",
    "CustomGestureTemplate",
    "DynamicGesture",
    "DynamicGestureResult",
    "GestureFrameWindow",
    "GesturePhase",
    "HandSide",
    "HandState",
    "Landmark",
    "LANDMARK_NAMES",
    "StaticGesture",
    "StaticGestureResult",
    # Services
    "GestureActionSettings",
    "GestureDynamicSettings",
    "GestureEngine",
    "GestureSettings",
    "GestureStaticSettings",
    "GestureTrackingSettings",
    # Module
    "GestureModule",
    "build_gesture_module",
]