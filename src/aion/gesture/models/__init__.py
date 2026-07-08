"""Domain models for the AION gesture engine.

All models are pure dataclasses with no external dependencies.
The gesture layer consumes DetectedHand from the vision layer and
produces GestureResult / ActionTrigger for downstream consumers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class StaticGesture(str, Enum):
    """Known static (single-frame) gestures."""

    OPEN_PALM = "open_palm"
    CLOSED_FIST = "closed_fist"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    POINTING = "pointing"
    VICTORY = "victory"
    OK_SIGN = "ok_sign"
    PINCH = "pinch"
    THREE_FINGERS = "three_fingers"
    FOUR_FINGERS = "four_fingers"
    FIVE_FINGERS = "five_fingers"
    ROCK_SIGN = "rock_sign"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class DynamicGesture(str, Enum):
    """Known dynamic (motion-based) gestures."""

    SWIPE_LEFT = "swipe_left"
    SWIPE_RIGHT = "swipe_right"
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    CIRCLE_CLOCKWISE = "circle_clockwise"
    CIRCLE_COUNTER_CLOCKWISE = "circle_counter_clockwise"
    PUSH = "push"
    PULL = "pull"
    AIR_TAP = "air_tap"
    AIR_DRAG = "air_drag"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    ROTATE_CLOCKWISE = "rotate_clockwise"
    ROTATE_COUNTER_CLOCKWISE = "rotate_counter_clockwise"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class GesturePhase(str, Enum):
    """Lifecycle phase of a gesture event."""

    STARTED = "started"
    UPDATED = "updated"
    ENDED = "ended"
    CANCELLED = "cancelled"


class HandSide(str, Enum):
    """Which hand performed the gesture."""

    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Landmark model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Landmark:
    """Normalised (0–1) 3-D coordinate for a single hand joint."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def distance_to(self, other: "Landmark") -> float:
        """Euclidean distance to another landmark."""
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5


# Named landmark indices (MediaPipe hand convention — 21 keypoints).
# Other trackers must map their landmark sets to these names.
LANDMARK_NAMES: tuple[str, ...] = (
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
)


# ---------------------------------------------------------------------------
# Hand state snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HandState:
    """Complete snapshot of a tracked hand at one point in time."""

    hand_id: UUID = field(default_factory=uuid4)
    track_id: int | None = None
    side: HandSide = HandSide.UNKNOWN
    confidence: float = 1.0
    landmarks: dict[str, Landmark] = field(default_factory=dict)
    # Derived helpers filled by the tracker
    palm_center: Landmark = field(default_factory=Landmark)
    palm_normal: Landmark = field(default_factory=Landmark)  # orientation vector
    fingers_extended: tuple[bool, ...] = field(default_factory=tuple)  # thumb..pinky
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def extended_count(self) -> int:
        """Number of fingers currently extended."""
        return sum(self.fingers_extended)


# ---------------------------------------------------------------------------
# Static gesture result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StaticGestureResult:
    """Result of classifying a single static gesture from one HandState."""

    result_id: UUID = field(default_factory=uuid4)
    gesture: StaticGesture = StaticGesture.UNKNOWN
    confidence: float = 0.0
    hand_side: HandSide = HandSide.UNKNOWN
    track_id: int | None = None
    custom_label: str | None = None  # populated for CUSTOM gestures
    attributes: dict[str, Any] = field(default_factory=dict)
    detected_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def label(self) -> str:
        return self.custom_label if self.gesture == StaticGesture.CUSTOM else self.gesture.value


# ---------------------------------------------------------------------------
# Dynamic gesture result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DynamicGestureResult:
    """Result of recognising a completed or in-progress dynamic gesture."""

    result_id: UUID = field(default_factory=uuid4)
    gesture: DynamicGesture = DynamicGesture.UNKNOWN
    confidence: float = 0.0
    phase: GesturePhase = GesturePhase.STARTED
    hand_side: HandSide = HandSide.UNKNOWN
    track_id: int | None = None
    custom_label: str | None = None
    duration_seconds: float = 0.0
    trajectory: list[Landmark] = field(default_factory=list)  # palm centre path
    attributes: dict[str, Any] = field(default_factory=dict)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None

    @property
    def label(self) -> str:
        return self.custom_label if self.gesture == DynamicGesture.CUSTOM else self.gesture.value


# ---------------------------------------------------------------------------
# Gesture action mapping models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ActionMapping:
    """Maps a gesture label to a named action with optional parameters."""

    gesture_label: str             # StaticGesture.value or DynamicGesture.value
    action_name: str               # e.g. "zoom", "previous_desktop", "screenshot"
    parameters: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    cooldown_seconds: float = 0.5


@dataclass(frozen=True, slots=True)
class ActionTrigger:
    """Emitted when a mapped gesture fires an action."""

    trigger_id: UUID = field(default_factory=uuid4)
    action_name: str = ""
    gesture_label: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    hand_side: HandSide = HandSide.UNKNOWN
    confidence: float = 0.0
    triggered_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Custom gesture template
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CustomGestureTemplate:
    """Stores a user-recorded gesture for future matching."""

    template_id: UUID = field(default_factory=uuid4)
    label: str = ""
    hand_states: list[HandState] = field(default_factory=list)
    is_dynamic: bool = False
    description: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    attributes: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Frame window for dynamic recognition
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GestureFrameWindow:
    """Sliding window of HandState snapshots used by dynamic recognisers."""

    max_frames: int = 30
    _frames: list[HandState] = field(default_factory=list, init=False, repr=False)

    def push(self, state: HandState) -> None:
        self._frames.append(state)
        if len(self._frames) > self.max_frames:
            self._frames.pop(0)

    def frames(self) -> list[HandState]:
        return list(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def is_full(self) -> bool:
        return len(self._frames) >= self.max_frames
