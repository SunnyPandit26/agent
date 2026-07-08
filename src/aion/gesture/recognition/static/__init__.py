"""Static gesture recognition — rule-based classifier operating on a single HandState.

Each gesture is detected by inspecting the fingers_extended tuple and optional
landmark geometry.  The classifier is data-driven: built-in rules live in
``_STATIC_RULES`` and custom gestures can be registered at runtime.

Rules are evaluated in priority order; the first rule whose predicate
returns True wins.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from ...models import HandSide as HandSide, HandState, StaticGesture, StaticGestureResult


# Type alias for a classifier predicate
Predicate = Callable[[HandState], bool]


@dataclass(frozen=True, slots=True)
class StaticRule:
    """A named rule that maps a predicate to a StaticGesture."""

    name: str
    gesture: StaticGesture
    predicate: Predicate
    priority: int = 50  # lower = evaluated first


# ---------------------------------------------------------------------------
# Built-in predicates
# ---------------------------------------------------------------------------


def _ext(state: HandState) -> tuple[bool, bool, bool, bool, bool]:
    """Return (thumb, index, middle, ring, pinky) extension flags safely."""
    fe = state.fingers_extended
    if len(fe) >= 5:
        return fe[0], fe[1], fe[2], fe[3], fe[4]  # type: ignore[return-value]
    return (False, False, False, False, False)


def _is_open_palm(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return i and m and r and p  # all four fingers extended (thumb optional)


def _is_closed_fist(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return not i and not m and not r and not p


def _is_thumbs_up(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return t and not i and not m and not r and not p


def _is_thumbs_down(state: HandState) -> bool:
    # Same fingers as thumbs-up but palm_normal z flipped (facing down).
    # Without a full depth sensor we use the palm normal z < 0 heuristic.
    t, i, m, r, p = _ext(state)
    return t and not i and not m and not r and not p and state.palm_normal.z < 0


def _is_pointing(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return i and not m and not r and not p


def _is_victory(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return i and m and not r and not p


def _is_ok_sign(state: HandState) -> bool:
    """Thumb and index tips close together; other fingers extended."""
    t, i, m, r, p = _ext(state)
    thumb_tip = state.landmarks.get("THUMB_TIP")
    index_tip = state.landmarks.get("INDEX_TIP")
    if thumb_tip is None or index_tip is None:
        return False
    distance = thumb_tip.distance_to(index_tip)
    return distance < 0.07 and m and r and p


def _is_pinch(state: HandState) -> bool:
    """Thumb and index tips very close together; remaining fingers may vary."""
    thumb_tip = state.landmarks.get("THUMB_TIP")
    index_tip = state.landmarks.get("INDEX_TIP")
    if thumb_tip is None or index_tip is None:
        return False
    return thumb_tip.distance_to(index_tip) < 0.05


def _is_three_fingers(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return i and m and r and not p


def _is_four_fingers(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return i and m and r and p and not t


def _is_five_fingers(state: HandState) -> bool:
    t, i, m, r, p = _ext(state)
    return t and i and m and r and p


def _is_rock_sign(state: HandState) -> bool:
    """Index and pinky extended, others closed."""
    t, i, m, r, p = _ext(state)
    return i and not m and not r and p


# ---------------------------------------------------------------------------
# Default rule set  (priority order; thumbs_up before thumbs_down)
# ---------------------------------------------------------------------------

_STATIC_RULES: list[StaticRule] = [
    StaticRule("pinch",          StaticGesture.PINCH,          _is_pinch,          priority=5),
    StaticRule("ok_sign",        StaticGesture.OK_SIGN,        _is_ok_sign,        priority=10),
    StaticRule("thumbs_up",      StaticGesture.THUMBS_UP,      _is_thumbs_up,      priority=20),
    StaticRule("thumbs_down",    StaticGesture.THUMBS_DOWN,    _is_thumbs_down,    priority=25),
    StaticRule("rock_sign",      StaticGesture.ROCK_SIGN,      _is_rock_sign,      priority=30),
    StaticRule("pointing",       StaticGesture.POINTING,       _is_pointing,       priority=35),
    StaticRule("victory",        StaticGesture.VICTORY,        _is_victory,        priority=40),
    StaticRule("three_fingers",  StaticGesture.THREE_FINGERS,  _is_three_fingers,  priority=45),
    StaticRule("four_fingers",   StaticGesture.FOUR_FINGERS,   _is_four_fingers,   priority=50),
    StaticRule("five_fingers",   StaticGesture.FIVE_FINGERS,   _is_five_fingers,   priority=55),
    StaticRule("open_palm",      StaticGesture.OPEN_PALM,      _is_open_palm,      priority=60),
    StaticRule("closed_fist",    StaticGesture.CLOSED_FIST,    _is_closed_fist,    priority=70),
]


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


class StaticGestureRecognizer:
    """Rule-based static gesture classifier.

    Rules are evaluated in ascending priority order; the first matching rule
    wins.  Custom rules can be registered and will be evaluated before or
    after built-ins based on their priority value.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.6,
        extra_rules: list[StaticRule] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._threshold = confidence_threshold
        self._rules: list[StaticRule] = sorted(
            _STATIC_RULES + (extra_rules or []),
            key=lambda r: r.priority,
        )
        self._custom_rules: list[StaticRule] = []
        self._logger = logger or logging.getLogger(__name__)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_rule(self, rule: StaticRule) -> None:
        """Register a custom rule and re-sort the rule list."""
        self._custom_rules.append(rule)
        self._rules = sorted(
            _STATIC_RULES + self._custom_rules,
            key=lambda r: r.priority,
        )
        self._logger.debug("Registered static rule: %s (priority=%d)", rule.name, rule.priority)

    def classify(self, state: HandState) -> StaticGestureResult:
        """Classify a single HandState and return the best matching gesture."""
        for rule in self._rules:
            try:
                if rule.predicate(state):
                    return StaticGestureResult(
                        gesture=rule.gesture,
                        confidence=1.0,  # rule-based = deterministic
                        hand_side=state.side,
                        track_id=state.track_id,
                    )
            except Exception:
                self._logger.exception("Static rule '%s' raised an error", rule.name)

        return StaticGestureResult(
            gesture=StaticGesture.UNKNOWN,
            confidence=0.0,
            hand_side=state.side,
            track_id=state.track_id,
        )

    def classify_all(self, states: list[HandState]) -> list[StaticGestureResult]:
        """Classify multiple hand states and filter by confidence threshold."""
        results: list[StaticGestureResult] = []
        for state in states:
            result = self.classify(state)
            if result.gesture != StaticGesture.UNKNOWN:
                results.append(result)
        return results
