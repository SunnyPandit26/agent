"""Dynamic gesture recognition — trajectory-based motion classifier.

The recogniser maintains a per-track sliding window of HandState snapshots
and fires when it detects a complete motion pattern.

Gestures are detected by analysing:
  - Palm-centre trajectory (swipes, zoom, rotation)
  - Velocity and direction vectors
  - Temporal signatures (tap duration, circle continuity)
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from ...models import (
    DynamicGesture,
    DynamicGestureResult,
    GestureFrameWindow,
    GesturePhase,
    HandSide as HandSide,
    HandState,
    Landmark,
)


@dataclass(frozen=True, slots=True)
class DynamicRule:
    """A named rule for dynamic gesture detection."""

    name: str
    gesture: DynamicGesture
    min_frames: int = 5
    max_frames: int = 60


# ---------------------------------------------------------------------------
# Trajectory helpers
# ---------------------------------------------------------------------------


def _trajectory(window: GestureFrameWindow) -> list[Landmark]:
    return [s.palm_center for s in window.frames()]


def _displacement(traj: list[Landmark]) -> tuple[float, float]:
    """Net dx, dy from first to last point."""
    if len(traj) < 2:
        return 0.0, 0.0
    return traj[-1].x - traj[0].x, traj[-1].y - traj[0].y


def _path_length(traj: list[Landmark]) -> float:
    total = 0.0
    for i in range(1, len(traj)):
        total += traj[i].distance_to(traj[i - 1])
    return total


def _avg_z_velocity(window: GestureFrameWindow) -> float:
    """Mean frame-to-frame z (depth) change; push=away(+z), pull=toward(-z)."""
    frames = window.frames()
    if len(frames) < 2:
        return 0.0
    deltas = [frames[i].palm_center.z - frames[i - 1].palm_center.z for i in range(1, len(frames))]
    return sum(deltas) / len(deltas)


def _circularity(traj: list[Landmark]) -> float:
    """Returns a score in [0,1] — 1 = perfect circle. Uses path vs bbox ratio."""
    if len(traj) < 6:
        return 0.0
    xs = [p.x for p in traj]
    ys = [p.y for p in traj]
    bbox_diag = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5
    path = _path_length(traj)
    expected_circ = math.pi * bbox_diag  # circumference of circle with that diameter
    if expected_circ < 1e-6:
        return 0.0
    ratio = min(path / expected_circ, 1.0)
    return ratio


def _winding_direction(traj: list[Landmark]) -> float:
    """Signed winding number approximation. Positive = CCW, negative = CW."""
    total = 0.0
    cx = sum(p.x for p in traj) / len(traj)
    cy = sum(p.y for p in traj) / len(traj)
    for i in range(len(traj)):
        a = traj[i]
        b = traj[(i + 1) % len(traj)]
        ax, ay = a.x - cx, a.y - cy
        bx, by = b.x - cx, b.y - cy
        total += ax * by - ay * bx  # cross product z-component
    return total


def _pinch_velocity(window: GestureFrameWindow) -> float:
    """Change in thumb-index distance across the window (negative = pinch)."""
    frames = window.frames()
    if len(frames) < 2:
        return 0.0

    def _tip_dist(state: HandState) -> float | None:
        tt = state.landmarks.get("THUMB_TIP")
        it = state.landmarks.get("INDEX_TIP")
        if tt and it:
            return tt.distance_to(it)
        return None

    first_d = _tip_dist(frames[0])
    last_d = _tip_dist(frames[-1])
    if first_d is None or last_d is None:
        return 0.0
    return last_d - first_d  # negative = zoom_in, positive = zoom_out


# ---------------------------------------------------------------------------
# Dynamic gesture recogniser
# ---------------------------------------------------------------------------


class DynamicGestureRecognizer:
    """Trajectory-based dynamic gesture recogniser.

    Uses a per-track sliding GestureFrameWindow and fires a
    DynamicGestureResult when a motion pattern is detected.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        frame_window_size: int = 30,
        swipe_threshold: float = 0.18,
        z_push_threshold: float = 0.012,
        tap_max_frames: int = 8,
        circle_score_threshold: float = 0.55,
        logger: logging.Logger | None = None,
    ) -> None:
        self._threshold = confidence_threshold
        self._window_size = frame_window_size
        self._swipe_thresh = swipe_threshold
        self._z_push_thresh = z_push_threshold
        self._tap_max = tap_max_frames
        self._circle_thresh = circle_score_threshold
        self._logger = logger or logging.getLogger(__name__)

        # One window per track_id (or 0 for untracked)
        self._windows: dict[int, GestureFrameWindow] = defaultdict(
            lambda: GestureFrameWindow(max_frames=self._window_size)
        )
        self._active_gestures: dict[int, DynamicGestureResult] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push_frame(self, state: HandState) -> list[DynamicGestureResult]:
        """Feed one HandState frame and return any completed gesture results."""
        key = state.track_id or 0
        window = self._windows[key]
        window.push(state)

        results: list[DynamicGestureResult] = []

        if len(window) >= 5:
            detected = self._evaluate_window(window, state)
            if detected is not None:
                results.append(detected)
                window.clear()  # reset after detection

        return results

    def reset(self, track_id: int | None = None) -> None:
        """Clear window(s). Pass track_id to clear a specific track."""
        if track_id is not None:
            self._windows[track_id].clear()
        else:
            for w in self._windows.values():
                w.clear()

    # ------------------------------------------------------------------
    # Detection logic
    # ------------------------------------------------------------------

    def _evaluate_window(
        self,
        window: GestureFrameWindow,
        current: HandState,
    ) -> DynamicGestureResult | None:
        traj = _trajectory(window)
        dx, dy = _displacement(traj)
        path = _path_length(traj)
        adx, ady = abs(dx), abs(dy)

        # ---------------------------------------------------------------
        # Swipe detection (dominant axis must exceed threshold)
        # ---------------------------------------------------------------
        if adx > self._swipe_thresh and adx > ady * 1.5 and path > self._swipe_thresh:
            gesture = DynamicGesture.SWIPE_RIGHT if dx > 0 else DynamicGesture.SWIPE_LEFT
            return self._make_result(gesture, window, current, confidence=min(adx * 4, 1.0))

        if ady > self._swipe_thresh and ady > adx * 1.5 and path > self._swipe_thresh:
            gesture = DynamicGesture.SWIPE_DOWN if dy > 0 else DynamicGesture.SWIPE_UP
            return self._make_result(gesture, window, current, confidence=min(ady * 4, 1.0))

        # ---------------------------------------------------------------
        # Circle detection
        # ---------------------------------------------------------------
        if len(traj) >= 12:
            circ = _circularity(traj)
            if circ > self._circle_thresh:
                winding = _winding_direction(traj)
                gesture = (
                    DynamicGesture.CIRCLE_COUNTER_CLOCKWISE
                    if winding > 0
                    else DynamicGesture.CIRCLE_CLOCKWISE
                )
                return self._make_result(gesture, window, current, confidence=circ)

        # ---------------------------------------------------------------
        # Push / Pull (depth / z axis)
        # ---------------------------------------------------------------
        avg_z = _avg_z_velocity(window)
        if abs(avg_z) > self._z_push_thresh:
            gesture = DynamicGesture.PUSH if avg_z > 0 else DynamicGesture.PULL
            return self._make_result(
                gesture, window, current, confidence=min(abs(avg_z) / self._z_push_thresh, 1.0)
            )

        # ---------------------------------------------------------------
        # Air tap (quick down-up motion with small displacement)
        # ---------------------------------------------------------------
        frames = window.frames()
        if 4 <= len(frames) <= self._tap_max and adx < 0.08 and ady < 0.15:
            mid = len(frames) // 2
            peak_dy = frames[mid].palm_center.y - frames[0].palm_center.y
            end_dy = frames[-1].palm_center.y - frames[0].palm_center.y
            if peak_dy > 0.05 and abs(end_dy) < 0.03:
                return self._make_result(DynamicGesture.AIR_TAP, window, current, confidence=0.75)

        # ---------------------------------------------------------------
        # Zoom (pinch-distance change with two-hand or single-hand proxy)
        # ---------------------------------------------------------------
        pinch_vel = _pinch_velocity(window)
        if abs(pinch_vel) > 0.04:
            gesture = DynamicGesture.ZOOM_OUT if pinch_vel > 0 else DynamicGesture.ZOOM_IN
            return self._make_result(
                gesture, window, current, confidence=min(abs(pinch_vel) * 10, 1.0)
            )

        return None

    @staticmethod
    def _make_result(
        gesture: DynamicGesture,
        window: GestureFrameWindow,
        current: HandState,
        confidence: float = 1.0,
    ) -> DynamicGestureResult:
        frames = window.frames()
        traj = [s.palm_center for s in frames]
        return DynamicGestureResult(
            gesture=gesture,
            confidence=round(min(max(confidence, 0.0), 1.0), 4),
            phase=GesturePhase.ENDED,
            hand_side=current.side,
            track_id=current.track_id,
            trajectory=traj,
            duration_seconds=len(frames) / 30.0,  # assume ~30fps
            ended_at=datetime.now(timezone.utc),
        )
