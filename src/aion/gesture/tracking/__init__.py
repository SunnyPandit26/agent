"""Hand tracker — converts DetectedHand vision results into HandState snapshots.

The tracker is responsible for:
  - Normalising raw landmark coordinates from any vision backend
  - Computing derived helpers (palm centre, finger extension flags)
  - Assigning/maintaining track IDs across frames
  - Smoothing landmark positions to reduce jitter
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ...vision.models import DetectedHand
from ..models import GestureFrameWindow as GestureFrameWindow, HandSide, HandState, Landmark


@dataclass(slots=True)
class HandTracker:
    """Converts vision DetectedHand results into enriched HandState objects.

    Smoothing is applied via exponential moving average (alpha parameter).
    Track IDs are preserved from the upstream HandDetector.
    """

    smoothing_alpha: float = 0.7   # 0=max smoothing  1=no smoothing
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger(__name__), repr=False
    )
    # per-track smoothed landmarks keyed by track_id (or 0 for untracked)
    _smooth_cache: dict[int, dict[str, Landmark]] = field(
        default_factory=dict, init=False, repr=False
    )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, detected_hands: list[DetectedHand]) -> list[HandState]:
        """Convert a list of DetectedHand into enriched HandState objects."""
        states: list[HandState] = []
        for hand in detected_hands:
            state = self._convert(hand)
            if state is not None:
                states.append(state)
        return states

    def reset(self) -> None:
        """Clear all smoothing caches."""
        self._smooth_cache.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _convert(self, hand: DetectedHand) -> HandState | None:
        raw_landmarks = self._parse_landmarks(hand.landmarks)
        if not raw_landmarks:
            # Build a minimal stub from bounding box centroid
            cx = (hand.bounding_box.x + hand.bounding_box.width // 2) / 640
            cy = (hand.bounding_box.y + hand.bounding_box.height // 2) / 480
            raw_landmarks = {"WRIST": Landmark(cx, cy, 0.0)}

        track_key = hand.track_id if hand.track_id is not None else 0
        smoothed = self._apply_smoothing(track_key, raw_landmarks)

        palm_center = self._compute_palm_center(smoothed)
        fingers_extended = self._compute_finger_extension(smoothed)
        palm_normal = self._compute_palm_normal(smoothed)
        side = HandSide(hand.handedness) if hand.handedness in ("left", "right") else HandSide.UNKNOWN

        return HandState(
            track_id=hand.track_id,
            side=side,
            confidence=hand.confidence,
            landmarks=smoothed,
            palm_center=palm_center,
            palm_normal=palm_normal,
            fingers_extended=fingers_extended,
        )

    def _parse_landmarks(self, raw: dict[str, tuple[int, int, float]]) -> dict[str, Landmark]:
        """Convert raw vision landmarks (pixel, pixel, depth) to normalised Landmark."""
        result: dict[str, Landmark] = {}
        for name, coords in raw.items():
            if len(coords) >= 3:
                result[name] = Landmark(x=float(coords[0]), y=float(coords[1]), z=float(coords[2]))
            elif len(coords) == 2:
                result[name] = Landmark(x=float(coords[0]), y=float(coords[1]), z=0.0)
        return result

    def _apply_smoothing(
        self,
        track_key: int,
        current: dict[str, Landmark],
    ) -> dict[str, Landmark]:
        """EMA smoothing: new = alpha * current + (1-alpha) * previous."""
        alpha = self.smoothing_alpha
        previous = self._smooth_cache.get(track_key, {})
        smoothed: dict[str, Landmark] = {}
        for name, lm in current.items():
            prev = previous.get(name, lm)
            smoothed[name] = Landmark(
                x=alpha * lm.x + (1 - alpha) * prev.x,
                y=alpha * lm.y + (1 - alpha) * prev.y,
                z=alpha * lm.z + (1 - alpha) * prev.z,
            )
        self._smooth_cache[track_key] = smoothed
        return smoothed

    @staticmethod
    def _compute_palm_center(landmarks: dict[str, Landmark]) -> Landmark:
        """Centroid of wrist + MCP joints."""
        keys = ("WRIST", "INDEX_MCP", "MIDDLE_MCP", "RING_MCP", "PINKY_MCP")
        pts = [landmarks[k] for k in keys if k in landmarks]
        if not pts:
            return Landmark()
        return Landmark(
            x=sum(p.x for p in pts) / len(pts),
            y=sum(p.y for p in pts) / len(pts),
            z=sum(p.z for p in pts) / len(pts),
        )

    @staticmethod
    def _compute_finger_extension(landmarks: dict[str, Landmark]) -> tuple[bool, ...]:
        """Return (thumb, index, middle, ring, pinky) extension flags.

        A finger is considered extended when its tip y-coordinate is above
        (smaller y = higher on screen) its MCP joint — a reliable heuristic
        that works without depth or angle computations.
        """
        checks = [
            ("THUMB_TIP", "THUMB_MCP"),
            ("INDEX_TIP", "INDEX_MCP"),
            ("MIDDLE_TIP", "MIDDLE_MCP"),
            ("RING_TIP", "RING_MCP"),
            ("PINKY_TIP", "PINKY_MCP"),
        ]
        result: list[bool] = []
        for tip_key, mcp_key in checks:
            tip = landmarks.get(tip_key)
            mcp = landmarks.get(mcp_key)
            if tip is None or mcp is None:
                result.append(False)
            else:
                result.append(tip.y < mcp.y)
        return tuple(result)

    @staticmethod
    def _compute_palm_normal(landmarks: dict[str, Landmark]) -> Landmark:
        """Approximate palm orientation using cross product of two palm edges."""
        wrist = landmarks.get("WRIST")
        index_mcp = landmarks.get("INDEX_MCP")
        pinky_mcp = landmarks.get("PINKY_MCP")
        if not all([wrist, index_mcp, pinky_mcp]):
            return Landmark()

        # Edge vectors from wrist
        ex = index_mcp.x - wrist.x  # type: ignore[union-attr]
        ey = index_mcp.y - wrist.y  # type: ignore[union-attr]
        fx = pinky_mcp.x - wrist.x  # type: ignore[union-attr]
        fy = pinky_mcp.y - wrist.y  # type: ignore[union-attr]

        # 2-D cross product gives z of the normal (z pointing toward/away camera)
        nz = ex * fy - ey * fx
        mag = abs(nz) or 1.0
        return Landmark(x=0.0, y=0.0, z=nz / mag)
