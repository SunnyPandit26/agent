"""Gesture Engine service — orchestrates tracking, recognition, mapping and events.

The GestureEngine is the single entry-point for all gesture logic.
It is fed ProcessedFrame objects from the Vision Engine (via EventBus subscription
or direct call), produces ActionTriggers, and publishes all gesture events.
"""

from __future__ import annotations

import logging

from ...core.event_bus import Event, EventBus, EventPriority
from ...vision.models import ProcessedFrame
from ..events import GestureEventNames
from ..mapping import GestureActionMapper
from ..models import (
    ActionMapping,
    ActionTrigger,
    CustomGestureTemplate,
    DynamicGestureResult,
    GestureFrameWindow,
    HandSide,
    HandState,
    StaticGestureResult,
)
from ..recognition import DynamicGestureRecognizer, StaticGestureRecognizer
from ..recognition.custom import CustomGestureRecorder
from ..tracking import HandTracker
from .settings import GestureSettings


class GestureEngine:
    """High-level gesture processing service.

    Flow per-frame:
      DetectedHand[]  →  HandTracker  →  HandState[]
      HandState[]     →  StaticRecognizer  →  StaticGestureResult[]
      HandState[]     →  DynamicRecognizer →  DynamicGestureResult[]
      Results         →  CustomRecorder.match_*  →  (maybe CustomResult)
      Results         →  ActionMapper  →  ActionTrigger?
      All results     →  EventBus.publish(*)
    """

    def __init__(
        self,
        *,
        settings: GestureSettings,
        event_bus: EventBus,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger(__name__)

        self._tracker = HandTracker(
            smoothing_alpha=settings.tracking.smoothing_alpha,
        )
        self._static_recognizer = StaticGestureRecognizer(
            confidence_threshold=settings.static.confidence_threshold,
            logger=self._logger,
        )
        self._dynamic_recognizer = DynamicGestureRecognizer(
            confidence_threshold=settings.dynamic.confidence_threshold,
            frame_window_size=settings.dynamic.frame_window_size,
            swipe_threshold=settings.dynamic.swipe_threshold,
            z_push_threshold=settings.dynamic.z_push_threshold,
            tap_max_frames=settings.dynamic.tap_max_frames,
            circle_score_threshold=settings.dynamic.circle_score_threshold,
            logger=self._logger,
        )
        self._custom_recorder = CustomGestureRecorder(
            similarity_threshold=settings.static.custom_similarity_threshold,
            logger=self._logger,
        )
        dominant = HandSide(settings.action.dominant_hand)
        self._mapper = GestureActionMapper(
            dominant_hand=dominant,
            logger=self._logger,
        )

        self._running = False
        self._frames_processed = 0
        self._gestures_detected = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def stats(self) -> dict[str, int]:
        return {
            "frames_processed": self._frames_processed,
            "gestures_detected": self._gestures_detected,
        }

    async def start(self) -> None:
        self._running = True
        self._logger.info("GestureEngine started")
        await self._publish(GestureEventNames.GESTURE_ENGINE_STARTED, {})

    async def stop(self) -> None:
        self._running = False
        self._tracker.reset()
        self._dynamic_recognizer.reset()
        self._logger.info(
            "GestureEngine stopped — frames=%d gestures=%d",
            self._frames_processed,
            self._gestures_detected,
        )
        await self._publish(GestureEventNames.GESTURE_ENGINE_STOPPED, self.stats)

    async def process_frame(self, frame: ProcessedFrame) -> list[ActionTrigger]:
        """Process one vision ProcessedFrame and return any triggered actions."""
        if not self._running:
            return []

        self._frames_processed += 1
        hand_states = self._tracker.process(frame.hands)

        static_results = self._static_recognizer.classify_all(hand_states)
        dynamic_results: list[DynamicGestureResult] = []
        for state in hand_states:
            dynamic_results.extend(self._dynamic_recognizer.push_frame(state))

        # Custom gesture matching
        custom_static: list[StaticGestureResult] = []
        for state in hand_states:
            match = self._custom_recorder.match_static(state)
            if match is not None:
                custom_static.append(match)

        all_static = static_results + custom_static
        all_dynamic = dynamic_results

        # Publish events
        await self._publish_static(all_static)
        await self._publish_dynamic(all_dynamic)

        # Action mapping
        triggers: list[ActionTrigger] = []
        for result in all_static:
            trigger = self._mapper.resolve_static(result)
            if trigger:
                triggers.append(trigger)
                await self._publish_action(trigger)

        for result in all_dynamic:
            trigger = self._mapper.resolve_dynamic(result)
            if trigger:
                triggers.append(trigger)
                await self._publish_action(trigger)

        self._gestures_detected += len(all_static) + len(all_dynamic)
        return triggers

    # ------------------------------------------------------------------
    # Mapper management
    # ------------------------------------------------------------------

    def add_mapping(self, mapping: ActionMapping) -> None:
        self._mapper.add_mapping(mapping)

    def remove_mapping(self, gesture_label: str) -> bool:
        return self._mapper.remove_mapping(gesture_label)

    def list_mappings(self) -> list[ActionMapping]:
        return self._mapper.list_mappings()

    # ------------------------------------------------------------------
    # Custom gesture recording
    # ------------------------------------------------------------------

    def record_custom_static(self, label: str, state: HandState, description: str = "") -> str:
        tid = self._custom_recorder.record_static(label, state, description)
        return str(tid)

    def record_custom_dynamic(
        self, label: str, window: GestureFrameWindow, description: str = ""
    ) -> str:
        tid = self._custom_recorder.record_dynamic(label, window, description)
        return str(tid)

    def list_custom_templates(self) -> list[CustomGestureTemplate]:
        return self._custom_recorder.list_templates()

    # ------------------------------------------------------------------
    # Event publishing
    # ------------------------------------------------------------------

    async def _publish_static(self, results: list[StaticGestureResult]) -> None:
        for result in results:
            if result.gesture.value == "unknown":
                continue
            await self._publish(
                GestureEventNames.GESTURE_DETECTED,
                {
                    "type": "static",
                    "gesture": result.label,
                    "confidence": result.confidence,
                    "hand_side": result.hand_side.value,
                    "track_id": result.track_id,
                    "detected_at": result.detected_at.isoformat(),
                },
            )

    async def _publish_dynamic(self, results: list[DynamicGestureResult]) -> None:
        for result in results:
            if result.gesture.value == "unknown":
                continue
            phase_event = {
                "started": GestureEventNames.GESTURE_STARTED,
                "updated": GestureEventNames.GESTURE_UPDATED,
                "ended": GestureEventNames.GESTURE_ENDED,
                "cancelled": GestureEventNames.GESTURE_CANCELLED,
            }.get(result.phase.value, GestureEventNames.GESTURE_DETECTED)

            await self._publish(
                phase_event,
                {
                    "type": "dynamic",
                    "gesture": result.label,
                    "confidence": result.confidence,
                    "hand_side": result.hand_side.value,
                    "track_id": result.track_id,
                    "duration_seconds": result.duration_seconds,
                    "phase": result.phase.value,
                },
                priority=EventPriority.HIGH,
            )

    async def _publish_action(self, trigger: ActionTrigger) -> None:
        await self._publish(
            GestureEventNames.ACTION_TRIGGERED,
            {
                "action": trigger.action_name,
                "gesture": trigger.gesture_label,
                "parameters": trigger.parameters,
                "hand_side": trigger.hand_side.value,
                "confidence": trigger.confidence,
                "triggered_at": trigger.triggered_at.isoformat(),
            },
            priority=EventPriority.HIGH,
        )

    async def _publish(
        self,
        event_name: str,
        payload: dict,
        *,
        priority: EventPriority = EventPriority.NORMAL,
    ) -> None:
        try:
            await self._event_bus.publish(
                Event(name=event_name, payload=payload, source="gesture.engine"),
                priority=priority,
            )
        except Exception:
            self._logger.exception("Failed to publish gesture event %s", event_name)
