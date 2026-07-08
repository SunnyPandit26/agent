"""Gesture action mapping engine.

Maps gesture labels to named actions with parameters, cooldown enforcement,
dominant-hand filtering, and per-mapping enable/disable control.
"""

from __future__ import annotations

import logging
import time

from ..models import (
    ActionMapping,
    ActionTrigger,
    DynamicGestureResult,
    HandSide,
    StaticGestureResult,
)


# ---------------------------------------------------------------------------
# Default action map (gesture label → action name)
# Built-in mappings can be overridden or extended via configuration.
# ---------------------------------------------------------------------------

DEFAULT_MAPPINGS: list[ActionMapping] = [
    ActionMapping(gesture_label="pinch",         action_name="zoom",              parameters={"direction": "in"}),
    ActionMapping(gesture_label="swipe_left",    action_name="previous_desktop",  parameters={}),
    ActionMapping(gesture_label="swipe_right",   action_name="next_desktop",      parameters={}),
    ActionMapping(gesture_label="swipe_up",      action_name="expose_windows",    parameters={}),
    ActionMapping(gesture_label="swipe_down",    action_name="show_desktop",      parameters={}),
    ActionMapping(gesture_label="open_palm",     action_name="pause_media",       parameters={}),
    ActionMapping(gesture_label="victory",       action_name="screenshot",        parameters={}),
    ActionMapping(gesture_label="thumbs_up",     action_name="volume_up",         parameters={"step": 5}),
    ActionMapping(gesture_label="thumbs_down",   action_name="volume_down",       parameters={"step": 5}),
    ActionMapping(gesture_label="air_tap",       action_name="left_click",        parameters={}),
    ActionMapping(gesture_label="zoom_in",       action_name="zoom_in",           parameters={}),
    ActionMapping(gesture_label="zoom_out",      action_name="zoom_out",          parameters={}),
    ActionMapping(gesture_label="rock_sign",     action_name="toggle_mute",       parameters={}),
    ActionMapping(gesture_label="pointing",      action_name="mouse_move_mode",   parameters={}),
    ActionMapping(gesture_label="circle_clockwise",         action_name="rotate_right",  parameters={}),
    ActionMapping(gesture_label="circle_counter_clockwise", action_name="rotate_left",   parameters={}),
]


class GestureActionMapper:
    """Resolves gesture results to ActionTrigger objects.

    Responsibilities:
      - Look up gesture label in the mapping table
      - Enforce cooldown (per action, not per gesture)
      - Apply dominant-hand filter if configured
      - Emit ActionTrigger for each matched + cooled-down mapping
    """

    def __init__(
        self,
        mappings: list[ActionMapping] | None = None,
        dominant_hand: HandSide = HandSide.UNKNOWN,
        logger: logging.Logger | None = None,
    ) -> None:
        self._dominant_hand = dominant_hand
        self._logger = logger or logging.getLogger(__name__)
        # Index by gesture label for O(1) lookup
        self._mappings: dict[str, ActionMapping] = {}
        for m in (mappings or DEFAULT_MAPPINGS):
            self._mappings[m.gesture_label] = m
        # Per-action cooldown tracking (action_name → last_triggered timestamp)
        self._last_triggered: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_mapping(self, mapping: ActionMapping) -> None:
        """Register or replace a gesture→action mapping."""
        self._mappings[mapping.gesture_label] = mapping
        self._logger.debug("Mapping added: '%s' → '%s'", mapping.gesture_label, mapping.action_name)

    def remove_mapping(self, gesture_label: str) -> bool:
        """Remove a mapping. Returns True if it existed."""
        removed = self._mappings.pop(gesture_label, None)
        return removed is not None

    def list_mappings(self) -> list[ActionMapping]:
        return list(self._mappings.values())

    def resolve_static(self, result: StaticGestureResult) -> ActionTrigger | None:
        """Try to map a static gesture result to an action trigger."""
        return self._resolve(result.label, result.hand_side, result.confidence)

    def resolve_dynamic(self, result: DynamicGestureResult) -> ActionTrigger | None:
        """Try to map a dynamic gesture result to an action trigger."""
        return self._resolve(result.label, result.hand_side, result.confidence)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve(
        self,
        gesture_label: str,
        hand_side: HandSide,
        confidence: float,
    ) -> ActionTrigger | None:
        mapping = self._mappings.get(gesture_label)
        if mapping is None or not mapping.enabled:
            return None

        # Dominant-hand filter
        if (
            self._dominant_hand not in (HandSide.UNKNOWN, HandSide.BOTH)
            and hand_side not in (HandSide.UNKNOWN, self._dominant_hand)
        ):
            self._logger.debug(
                "Gesture '%s' from hand %s skipped (dominant=%s)",
                gesture_label,
                hand_side,
                self._dominant_hand,
            )
            return None

        # Cooldown check
        now = time.monotonic()
        last = self._last_triggered.get(mapping.action_name, 0.0)
        if now - last < mapping.cooldown_seconds:
            self._logger.debug(
                "Action '%s' in cooldown (%.2fs remaining)",
                mapping.action_name,
                mapping.cooldown_seconds - (now - last),
            )
            return None

        self._last_triggered[mapping.action_name] = now
        trigger = ActionTrigger(
            action_name=mapping.action_name,
            gesture_label=gesture_label,
            parameters=dict(mapping.parameters),
            hand_side=hand_side,
            confidence=confidence,
        )
        self._logger.info(
            "Action triggered: '%s' ← gesture '%s' (confidence=%.2f)",
            mapping.action_name,
            gesture_label,
            confidence,
        )
        return trigger
