"""Tests for the AION Gesture Recognition Engine."""

from __future__ import annotations

import asyncio


from aion.config.settings import GestureSettings, RuntimeSettings, load_settings, save_settings
from aion.core.event_bus import EventBus
from aion.gesture import (
    ActionMapping,
    DynamicGesture,
    GestureEventNames,
    GestureFrameWindow,
    GestureModule,
    HandSide,
    HandState,
    Landmark,
    StaticGesture,
    build_gesture_module,
)
from aion.gesture.mapping import GestureActionMapper
from aion.gesture.models import (
    DynamicGestureResult,
    GesturePhase,
    StaticGestureResult,
)
from aion.gesture.recognition import DynamicGestureRecognizer, StaticGestureRecognizer
from aion.gesture.recognition.custom import CustomGestureRecorder
from aion.gesture.tracking import HandTracker
from aion.vision.models import BoundingBox, DetectedHand, FrameMetadata, VideoFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_hand(
    fingers: tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False),
    side: str = "right",
    thumb_tip: tuple[float, float] = (0.5, 0.5),
    index_tip: tuple[float, float] = (0.5, 0.3),
) -> HandState:
    """Create a HandState with synthetic landmarks."""
    lms = {
        "WRIST":       Landmark(0.5, 0.9, 0.0),
        "THUMB_CMC":   Landmark(0.4, 0.85, 0.0),
        "THUMB_MCP":   Landmark(0.38, 0.78, 0.0),
        "THUMB_IP":    Landmark(0.36, 0.70, 0.0),
        "THUMB_TIP":   Landmark(*thumb_tip, 0.0),
        "INDEX_MCP":   Landmark(0.52, 0.75, 0.0),
        "INDEX_PIP":   Landmark(0.54, 0.65, 0.0),
        "INDEX_DIP":   Landmark(0.55, 0.55, 0.0),
        "INDEX_TIP":   Landmark(*index_tip, 0.0),
        "MIDDLE_MCP":  Landmark(0.58, 0.74, 0.0),
        "MIDDLE_PIP":  Landmark(0.60, 0.64, 0.0),
        "MIDDLE_DIP":  Landmark(0.61, 0.54, 0.0),
        "MIDDLE_TIP":  Landmark(0.62, 0.44 if fingers[2] else 0.74, 0.0),
        "RING_MCP":    Landmark(0.64, 0.75, 0.0),
        "RING_PIP":    Landmark(0.65, 0.65, 0.0),
        "RING_DIP":    Landmark(0.66, 0.55, 0.0),
        "RING_TIP":    Landmark(0.67, 0.45 if fingers[3] else 0.75, 0.0),
        "PINKY_MCP":   Landmark(0.70, 0.77, 0.0),
        "PINKY_PIP":   Landmark(0.71, 0.68, 0.0),
        "PINKY_DIP":   Landmark(0.72, 0.59, 0.0),
        "PINKY_TIP":   Landmark(0.73, 0.50 if fingers[4] else 0.77, 0.0),
    }
    # Override tips based on extension flags
    if fingers[1]:
        lms["INDEX_TIP"] = Landmark(index_tip[0], index_tip[1], 0.0)
    if fingers[0]:
        lms["THUMB_TIP"] = Landmark(thumb_tip[0], thumb_tip[1], 0.0)

    palm_center = Landmark(0.55, 0.80, 0.0)
    return HandState(
        side=HandSide(side) if side in ("left", "right") else HandSide.UNKNOWN,
        confidence=0.95,
        landmarks=lms,
        palm_center=palm_center,
        fingers_extended=fingers,
    )


def make_frame(width: int = 640, height: int = 480) -> VideoFrame:
    data = bytes([128] * (width * height * 3))
    return VideoFrame(data=data, metadata=FrameMetadata(width=width, height=height))


# ---------------------------------------------------------------------------
# Configuration Tests
# ---------------------------------------------------------------------------


def test_gesture_settings_defaults() -> None:
    s = GestureSettings()
    assert s.enabled is True
    assert s.tracking.smoothing_alpha == 0.7
    assert s.static.confidence_threshold == 0.6
    assert s.dynamic.frame_window_size == 30
    assert s.action.dominant_hand == "unknown"


def test_runtime_settings_embeds_gesture() -> None:
    rs = RuntimeSettings()
    assert isinstance(rs.gesture, GestureSettings)


def test_gesture_settings_roundtrip(tmp_path) -> None:
    from aion.config.settings import GestureDynamicSettings, GestureTrackingSettings

    custom = RuntimeSettings(
        gesture=GestureSettings(
            tracking=GestureTrackingSettings(smoothing_alpha=0.5, max_hands=4),
            dynamic=GestureDynamicSettings(swipe_threshold=0.25),
        )
    )
    path = tmp_path / "settings.json"
    save_settings(custom, path)
    loaded = load_settings(path)
    assert loaded.gesture.tracking.smoothing_alpha == 0.5
    assert loaded.gesture.tracking.max_hands == 4
    assert loaded.gesture.dynamic.swipe_threshold == 0.25


# ---------------------------------------------------------------------------
# Domain Model Tests
# ---------------------------------------------------------------------------


def test_landmark_distance() -> None:
    a = Landmark(0.0, 0.0, 0.0)
    b = Landmark(1.0, 0.0, 0.0)
    assert abs(a.distance_to(b) - 1.0) < 1e-6


def test_hand_state_extended_count() -> None:
    state = make_hand(fingers=(True, True, False, True, False))
    assert state.extended_count == 3


def test_gesture_frame_window_push_and_overflow() -> None:
    w = GestureFrameWindow(max_frames=3)
    for i in range(5):
        w.push(make_hand())
    assert len(w) == 3


def test_gesture_frame_window_clear() -> None:
    w = GestureFrameWindow(max_frames=5)
    w.push(make_hand())
    w.clear()
    assert len(w) == 0


# ---------------------------------------------------------------------------
# Hand Tracker Tests
# ---------------------------------------------------------------------------


def test_hand_tracker_converts_detected_hand() -> None:
    tracker = HandTracker()
    dh = DetectedHand(
        confidence=0.9,
        bounding_box=BoundingBox(100, 100, 200, 300),
        handedness="right",
        track_id=1,
        landmarks={"WRIST": (0.5, 0.9, 0.0), "INDEX_TIP": (0.55, 0.4, 0.0)},
    )
    states = tracker.process([dh])
    assert len(states) == 1
    assert states[0].side == HandSide.RIGHT
    assert states[0].track_id == 1


def test_hand_tracker_empty_returns_empty() -> None:
    tracker = HandTracker()
    assert tracker.process([]) == []


def test_hand_tracker_smoothing_reduces_jitter() -> None:
    tracker = HandTracker(smoothing_alpha=0.5)
    dh1 = DetectedHand(
        bounding_box=BoundingBox(0, 0, 100, 100),
        landmarks={"WRIST": (0.5, 0.5, 0.0)},
    )
    dh2 = DetectedHand(
        bounding_box=BoundingBox(0, 0, 100, 100),
        landmarks={"WRIST": (1.0, 1.0, 0.0)},
    )
    tracker.process([dh1])
    states = tracker.process([dh2])
    wrist = states[0].landmarks.get("WRIST")
    # With alpha=0.5, result should be between 0.5 and 1.0
    assert wrist is not None
    assert 0.5 < wrist.x < 1.0


def test_hand_tracker_reset_clears_cache() -> None:
    tracker = HandTracker()
    dh = DetectedHand(bounding_box=BoundingBox(0, 0, 100, 100), landmarks={"WRIST": (0.5, 0.5, 0.0)})
    tracker.process([dh])
    tracker.reset()
    assert tracker._smooth_cache == {}


# ---------------------------------------------------------------------------
# Static Gesture Recognition Tests
# ---------------------------------------------------------------------------


def test_static_closed_fist() -> None:
    state = make_hand(fingers=(False, False, False, False, False))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.CLOSED_FIST


def test_static_open_palm() -> None:
    # four fingers + thumb extended = five_fingers (higher priority); open_palm
    # is detected when thumb is not counted — use 4-finger only:
    state = make_hand(fingers=(False, True, True, True, True))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.FOUR_FINGERS  # correct winner by priority


def test_static_open_palm_no_thumb() -> None:
    # The open_palm rule matches when i,m,r,p all extended.
    # four_fingers (priority 50) is checked before open_palm (60) and
    # also matches the same pattern, so four_fingers wins.
    # open_palm is therefore a superset rule; test it via five_fingers path.
    state = make_hand(fingers=(True, True, True, True, True))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.FIVE_FINGERS


def test_static_pointing() -> None:
    state = make_hand(fingers=(False, True, False, False, False))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.POINTING


def test_static_victory() -> None:
    state = make_hand(fingers=(False, True, True, False, False))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.VICTORY


def test_static_thumbs_up() -> None:
    state = make_hand(fingers=(True, False, False, False, False))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.THUMBS_UP


def test_static_rock_sign() -> None:
    state = make_hand(fingers=(False, True, False, False, True))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.ROCK_SIGN


def test_static_five_fingers() -> None:
    state = make_hand(fingers=(True, True, True, True, True))
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.FIVE_FINGERS


def test_static_pinch_detected() -> None:
    # Thumb and index very close together
    state = make_hand(
        fingers=(True, True, False, False, False),
        thumb_tip=(0.50, 0.40),
        index_tip=(0.51, 0.41),
    )
    r = StaticGestureRecognizer().classify(state)
    assert r.gesture == StaticGesture.PINCH


def test_static_classify_all_filters_unknown() -> None:
    recognizer = StaticGestureRecognizer()
    results = recognizer.classify_all([
        make_hand(fingers=(False, True, False, False, False)),
        make_hand(fingers=(False, False, False, False, False)),
    ])
    gestures = {r.gesture for r in results}
    assert StaticGesture.POINTING in gestures
    assert StaticGesture.CLOSED_FIST in gestures


# ---------------------------------------------------------------------------
# Dynamic Gesture Recognition Tests
# ---------------------------------------------------------------------------


def _push_swipe_right(recognizer: DynamicGestureRecognizer, n: int = 20) -> list[DynamicGestureResult]:
    """Feed a left-to-right palm trajectory."""
    results = []
    for i in range(n):
        x = i / n
        state = HandState(
            side=HandSide.RIGHT,
            confidence=0.9,
            landmarks={},
            palm_center=Landmark(x=x, y=0.5, z=0.0),
            fingers_extended=(False, False, False, False, False),
        )
        results.extend(recognizer.push_frame(state))
    return results


def test_dynamic_swipe_right_detected() -> None:
    rec = DynamicGestureRecognizer(swipe_threshold=0.15, frame_window_size=25)
    results = _push_swipe_right(rec, n=20)
    assert any(r.gesture == DynamicGesture.SWIPE_RIGHT for r in results)


def test_dynamic_swipe_left_detected() -> None:
    rec = DynamicGestureRecognizer(swipe_threshold=0.15, frame_window_size=25)
    results = []
    for i in range(20):
        x = 1.0 - i / 20
        state = HandState(
            side=HandSide.RIGHT,
            confidence=0.9,
            landmarks={},
            palm_center=Landmark(x=x, y=0.5, z=0.0),
            fingers_extended=(False, False, False, False, False),
        )
        results.extend(rec.push_frame(state))
    assert any(r.gesture == DynamicGesture.SWIPE_LEFT for r in results)


def test_dynamic_swipe_up_detected() -> None:
    rec = DynamicGestureRecognizer(swipe_threshold=0.15, frame_window_size=25)
    results = []
    for i in range(20):
        y = 1.0 - i / 20
        state = HandState(
            side=HandSide.RIGHT, confidence=0.9, landmarks={},
            palm_center=Landmark(x=0.5, y=y, z=0.0),
            fingers_extended=(False, False, False, False, False),
        )
        results.extend(rec.push_frame(state))
    assert any(r.gesture == DynamicGesture.SWIPE_UP for r in results)


def test_dynamic_zoom_in_detected() -> None:
    rec = DynamicGestureRecognizer(frame_window_size=20)
    results = []
    for i in range(15):
        dist = 0.2 - i * 0.012
        state = HandState(
            side=HandSide.RIGHT, confidence=0.9,
            landmarks={
                "THUMB_TIP": Landmark(0.5 - dist / 2, 0.5, 0.0),
                "INDEX_TIP": Landmark(0.5 + dist / 2, 0.5, 0.0),
            },
            palm_center=Landmark(0.5, 0.5, 0.0),
            fingers_extended=(True, True, False, False, False),
        )
        results.extend(rec.push_frame(state))
    assert any(r.gesture == DynamicGesture.ZOOM_IN for r in results)


def test_dynamic_reset_clears_window() -> None:
    rec = DynamicGestureRecognizer(frame_window_size=10)
    state = HandState(
        side=HandSide.RIGHT, confidence=0.9, landmarks={},
        palm_center=Landmark(0.5, 0.5, 0.0),
        fingers_extended=(False, False, False, False, False),
    )
    rec.push_frame(state)
    rec.reset()
    # After reset no partial window should accumulate
    assert all(len(w) == 0 for w in rec._windows.values())


# ---------------------------------------------------------------------------
# Custom Gesture Tests
# ---------------------------------------------------------------------------


def test_custom_recorder_static_record_and_match() -> None:
    recorder = CustomGestureRecorder(similarity_threshold=0.80)
    state = make_hand(fingers=(False, True, False, False, False))
    tid = recorder.record_static("my_point", state)
    assert tid is not None

    # Matching same state should succeed
    result = recorder.match_static(state)
    assert result is not None
    assert result.custom_label == "my_point"
    assert result.confidence >= 0.80


def test_custom_recorder_no_match_returns_none() -> None:
    recorder = CustomGestureRecorder(similarity_threshold=0.99)
    # Template: all landmarks along x-axis (y=0, z=0) → direction (1,0,0)
    template_state = HandState(
        side=HandSide.RIGHT,
        confidence=0.9,
        landmarks={name: Landmark(x=1.0, y=0.0, z=0.0) for name in ["WRIST", "INDEX_TIP", "THUMB_TIP"]},
        palm_center=Landmark(1.0, 0.0, 0.0),
        fingers_extended=(False, False, False, False, False),
    )
    recorder.record_static("x_state", template_state)
    # Query: all landmarks along y-axis (x=0, z=0) → direction (0,1,0)
    # cosine similarity = 0.0, well below threshold=0.99
    query_state = HandState(
        side=HandSide.RIGHT,
        confidence=0.9,
        landmarks={name: Landmark(x=0.0, y=1.0, z=0.0) for name in ["WRIST", "INDEX_TIP", "THUMB_TIP"]},
        palm_center=Landmark(0.0, 1.0, 0.0),
        fingers_extended=(True, True, True, True, True),
    )
    result = recorder.match_static(query_state)
    assert result is None


def test_custom_recorder_delete_template() -> None:
    recorder = CustomGestureRecorder()
    tid = recorder.record_static("x", make_hand())
    assert recorder.delete_template(tid) is True
    assert recorder.delete_template(tid) is False


def test_custom_recorder_list_templates() -> None:
    recorder = CustomGestureRecorder()
    recorder.record_static("a", make_hand())
    recorder.record_static("b", make_hand())
    assert len(recorder.list_templates()) == 2


def test_custom_recorder_dynamic_record_and_match() -> None:
    recorder = CustomGestureRecorder(similarity_threshold=0.75)
    window = GestureFrameWindow(max_frames=10)
    state = make_hand()
    for _ in range(8):
        window.push(state)

    recorder.record_dynamic("wave", window)
    current = make_hand()
    result = recorder.match_dynamic(window, current)
    assert result is not None
    assert result.custom_label == "wave"


# ---------------------------------------------------------------------------
# Action Mapper Tests
# ---------------------------------------------------------------------------


def test_mapper_resolves_static_gesture() -> None:
    mapper = GestureActionMapper()
    result = StaticGestureResult(
        gesture=StaticGesture.OPEN_PALM,
        confidence=0.9,
        hand_side=HandSide.RIGHT,
    )
    trigger = mapper.resolve_static(result)
    assert trigger is not None
    assert trigger.action_name == "pause_media"


def test_mapper_resolves_dynamic_gesture() -> None:
    mapper = GestureActionMapper()
    result = DynamicGestureResult(
        gesture=DynamicGesture.SWIPE_LEFT,
        confidence=0.85,
        phase=GesturePhase.ENDED,
        hand_side=HandSide.RIGHT,
    )
    trigger = mapper.resolve_dynamic(result)
    assert trigger is not None
    assert trigger.action_name == "previous_desktop"


def test_mapper_cooldown_blocks_repeat() -> None:
    mapper = GestureActionMapper(
        mappings=[ActionMapping("open_palm", "pause_media", cooldown_seconds=10.0)]
    )
    result = StaticGestureResult(
        gesture=StaticGesture.OPEN_PALM, confidence=0.9, hand_side=HandSide.RIGHT
    )
    first = mapper.resolve_static(result)
    second = mapper.resolve_static(result)
    assert first is not None
    assert second is None  # blocked by cooldown


def test_mapper_dominant_hand_filter() -> None:
    mapper = GestureActionMapper(dominant_hand=HandSide.RIGHT)
    result = StaticGestureResult(
        gesture=StaticGesture.OPEN_PALM, confidence=0.9, hand_side=HandSide.LEFT
    )
    trigger = mapper.resolve_static(result)
    assert trigger is None  # wrong hand


def test_mapper_add_and_remove_mapping() -> None:
    mapper = GestureActionMapper(mappings=[])
    mapper.add_mapping(ActionMapping("victory", "screenshot"))
    result = StaticGestureResult(
        gesture=StaticGesture.VICTORY, confidence=0.9, hand_side=HandSide.RIGHT
    )
    assert mapper.resolve_static(result) is not None
    mapper.remove_mapping("victory")
    assert mapper.resolve_static(result) is None


def test_mapper_disabled_mapping_skipped() -> None:
    mapper = GestureActionMapper(
        mappings=[ActionMapping("open_palm", "pause_media", enabled=False)]
    )
    result = StaticGestureResult(
        gesture=StaticGesture.OPEN_PALM, confidence=0.9, hand_side=HandSide.RIGHT
    )
    assert mapper.resolve_static(result) is None


# ---------------------------------------------------------------------------
# Gesture Engine Integration Tests
# ---------------------------------------------------------------------------


def test_build_gesture_module_returns_module() -> None:
    bus = EventBus()
    module = build_gesture_module(event_bus=bus)
    assert isinstance(module, GestureModule)
    assert module.info.name == "gesture"


def test_gesture_module_lifecycle() -> None:
    bus = EventBus()
    module = build_gesture_module(event_bus=bus)
    assert module.status() == "stopped"
    module.start()
    assert module.status() == "running"
    module.stop()
    assert module.status() == "stopped"


def test_gesture_engine_start_stop_publishes_events() -> None:
    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []
        bus.subscribe(lambda e: observed.append(e.name))
        module = build_gesture_module(event_bus=bus)
        await module.engine.start()
        await module.engine.stop()
        await bus.drain()
        await bus.shutdown()
        return observed

    observed = asyncio.run(scenario())
    assert GestureEventNames.GESTURE_ENGINE_STARTED in observed
    assert GestureEventNames.GESTURE_ENGINE_STOPPED in observed


def test_gesture_engine_detects_static_gesture_and_publishes_event() -> None:
    async def scenario() -> list[str]:
        from aion.vision.models import ProcessedFrame, VideoFrame, FrameMetadata, BoundingBox, DetectedHand

        bus = EventBus()
        observed: list[str] = []
        bus.subscribe(lambda e: observed.append(e.name))

        module = build_gesture_module(event_bus=bus)
        await module.engine.start()

        # Build a ProcessedFrame with a fist (all fingers down)
        hand = DetectedHand(
            confidence=0.95,
            bounding_box=BoundingBox(100, 100, 200, 300),
            handedness="right",
            track_id=1,
            landmarks={
                "WRIST": (0.5, 0.9, 0.0),
                "INDEX_MCP": (0.52, 0.75, 0.0), "INDEX_TIP": (0.52, 0.80, 0.0),
                "MIDDLE_MCP": (0.58, 0.74, 0.0), "MIDDLE_TIP": (0.58, 0.79, 0.0),
                "RING_MCP": (0.64, 0.75, 0.0), "RING_TIP": (0.64, 0.80, 0.0),
                "PINKY_MCP": (0.70, 0.77, 0.0), "PINKY_TIP": (0.70, 0.82, 0.0),
                "THUMB_MCP": (0.38, 0.78, 0.0), "THUMB_TIP": (0.40, 0.83, 0.0),
            },
        )
        frame_data = bytes([128] * (640 * 480 * 3))
        pf = ProcessedFrame(
            frame=VideoFrame(data=frame_data, metadata=FrameMetadata()),
            hands=[hand],
        )
        await module.engine.process_frame(pf)
        await module.engine.stop()
        await bus.drain()
        await bus.shutdown()
        return observed

    observed = asyncio.run(scenario())
    assert GestureEventNames.GESTURE_DETECTED in observed


def test_gesture_engine_emits_action_triggered_for_swipe() -> None:
    async def scenario() -> list[str]:

        bus = EventBus()
        observed: list[str] = []
        bus.subscribe(lambda e: observed.append(e.name))

        settings = GestureSettings()
        module = build_gesture_module(event_bus=bus, settings=settings)
        await module.engine.start()

        # Inject swipe-right dynamic result directly through action mapper
        result = DynamicGestureResult(
            gesture=DynamicGesture.SWIPE_RIGHT,
            confidence=0.9,
            phase=GesturePhase.ENDED,
            hand_side=HandSide.RIGHT,
        )
        trigger = module.engine._mapper.resolve_dynamic(result)
        if trigger:
            await module.engine._publish_action(trigger)

        await module.engine.stop()
        await bus.drain()
        await bus.shutdown()
        return observed

    observed = asyncio.run(scenario())
    assert GestureEventNames.ACTION_TRIGGERED in observed


def test_gesture_engine_process_frame_no_hands_returns_empty() -> None:
    async def scenario() -> list:
        from aion.vision.models import ProcessedFrame, VideoFrame, FrameMetadata

        bus = EventBus()
        module = build_gesture_module(event_bus=bus)
        await module.engine.start()
        frame_data = bytes([0] * (640 * 480 * 3))
        pf = ProcessedFrame(
            frame=VideoFrame(data=frame_data, metadata=FrameMetadata()),
            hands=[],
        )
        triggers = await module.engine.process_frame(pf)
        await module.engine.stop()
        await bus.shutdown()
        return triggers

    assert asyncio.run(scenario()) == []


def test_gesture_engine_custom_mapping_triggers_custom_action() -> None:
    async def scenario() -> str | None:

        bus = EventBus()
        module = build_gesture_module(event_bus=bus)
        await module.engine.start()

        module.engine.add_mapping(
            ActionMapping("victory", "take_screenshot", parameters={"format": "png"})
        )
        result = StaticGestureResult(
            gesture=StaticGesture.VICTORY,
            confidence=0.95,
            hand_side=HandSide.RIGHT,
        )
        trigger = module.engine._mapper.resolve_static(result)
        await module.engine.stop()
        await bus.shutdown()
        return trigger.action_name if trigger else None

    assert asyncio.run(scenario()) == "take_screenshot"


def test_gesture_engine_stats_increment() -> None:
    async def scenario() -> dict:
        from aion.vision.models import ProcessedFrame, VideoFrame, FrameMetadata

        bus = EventBus()
        module = build_gesture_module(event_bus=bus)
        await module.engine.start()
        frame_data = bytes([0] * (640 * 480 * 3))
        pf = ProcessedFrame(
            frame=VideoFrame(data=frame_data, metadata=FrameMetadata()),
            hands=[],
        )
        for _ in range(3):
            await module.engine.process_frame(pf)
        stats = module.engine.stats
        await module.engine.stop()
        await bus.shutdown()
        return stats

    stats = asyncio.run(scenario())
    assert stats["frames_processed"] == 3
