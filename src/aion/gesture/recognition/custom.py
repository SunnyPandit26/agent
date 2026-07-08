"""Custom gesture recording and template matching.

Users can record a sequence of HandState frames as a template.
Future frames are matched against stored templates using cosine similarity
on flattened landmark vectors.  This serves as the foundation for
ML-based training when a model backend is plugged in later.
"""

from __future__ import annotations

import logging
import math
from uuid import UUID

from ..models import (
    CustomGestureTemplate,
    DynamicGesture,
    DynamicGestureResult,
    GestureFrameWindow,
    GesturePhase,
    HandState,
    Landmark,
    StaticGesture,
    StaticGestureResult,
)


def _flatten_landmarks(state: HandState) -> list[float]:
    """Flatten landmark dict to a fixed-length normalised vector."""
    from ..models import LANDMARK_NAMES

    vec: list[float] = []
    for name in LANDMARK_NAMES:
        lm = state.landmarks.get(name, Landmark())
        vec.extend([lm.x, lm.y, lm.z])
    return vec


def _vec_dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def _vec_norm(a: list[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    na, nb = _vec_norm(a), _vec_norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return _vec_dot(a, b) / (na * nb)


class CustomGestureRecorder:
    """Records user-defined gesture templates and matches incoming states.

    Static templates: match a single HandState (cosine similarity >= threshold).
    Dynamic templates: match a window of HandState frames (averaged similarity).
    """

    def __init__(
        self,
        similarity_threshold: float = 0.92,
        logger: logging.Logger | None = None,
    ) -> None:
        self._threshold = similarity_threshold
        self._templates: dict[UUID, CustomGestureTemplate] = {}
        self._logger = logger or logging.getLogger(__name__)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_static(self, label: str, state: HandState, description: str = "") -> UUID:
        """Record a single-frame static gesture template."""
        template = CustomGestureTemplate(
            label=label,
            hand_states=[state],
            is_dynamic=False,
            description=description,
        )
        self._templates[template.template_id] = template
        self._logger.info("Recorded static gesture template '%s' (id=%s)", label, template.template_id)
        return template.template_id

    def record_dynamic(
        self, label: str, window: GestureFrameWindow, description: str = ""
    ) -> UUID:
        """Record a multi-frame dynamic gesture template."""
        template = CustomGestureTemplate(
            label=label,
            hand_states=window.frames(),
            is_dynamic=True,
            description=description,
        )
        self._templates[template.template_id] = template
        self._logger.info(
            "Recorded dynamic gesture template '%s' (%d frames, id=%s)",
            label,
            len(window),
            template.template_id,
        )
        return template.template_id

    def delete_template(self, template_id: UUID) -> bool:
        """Remove a stored template. Returns True if it existed."""
        removed = self._templates.pop(template_id, None)
        return removed is not None

    def list_templates(self) -> list[CustomGestureTemplate]:
        return list(self._templates.values())

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def match_static(self, state: HandState) -> StaticGestureResult | None:
        """Try to match state against stored static templates."""
        best_score = 0.0
        best_template: CustomGestureTemplate | None = None

        query_vec = _flatten_landmarks(state)
        for template in self._templates.values():
            if template.is_dynamic or not template.hand_states:
                continue
            tpl_vec = _flatten_landmarks(template.hand_states[0])
            score = _cosine_similarity(query_vec, tpl_vec)
            if score > best_score:
                best_score = score
                best_template = template

        if best_template is not None and best_score >= self._threshold:
            return StaticGestureResult(
                gesture=StaticGesture.CUSTOM,
                confidence=round(best_score, 4),
                hand_side=state.side,
                track_id=state.track_id,
                custom_label=best_template.label,
            )
        return None

    def match_dynamic(self, window: GestureFrameWindow, current: HandState) -> DynamicGestureResult | None:
        """Try to match a frame window against stored dynamic templates."""
        query_frames = window.frames()
        if not query_frames:
            return None

        best_score = 0.0
        best_template: CustomGestureTemplate | None = None

        for template in self._templates.values():
            if not template.is_dynamic or not template.hand_states:
                continue
            score = self._window_similarity(query_frames, template.hand_states)
            if score > best_score:
                best_score = score
                best_template = template

        if best_template is not None and best_score >= self._threshold:
            from datetime import datetime, timezone

            return DynamicGestureResult(
                gesture=DynamicGesture.CUSTOM,
                confidence=round(best_score, 4),
                phase=GesturePhase.ENDED,
                hand_side=current.side,
                track_id=current.track_id,
                custom_label=best_template.label,
                trajectory=[s.palm_center for s in query_frames],
                ended_at=datetime.now(timezone.utc),
            )
        return None

    @staticmethod
    def _window_similarity(query: list[HandState], template: list[HandState]) -> float:
        """Average cosine similarity over resampled frame pairs."""
        if not query or not template:
            return 0.0
        # Resample template to same length as query (nearest-neighbour)
        n = len(query)
        resampled = [template[int(i * len(template) / n)] for i in range(n)]
        scores = [
            _cosine_similarity(_flatten_landmarks(q), _flatten_landmarks(t))
            for q, t in zip(query, resampled, strict=False)
        ]
        return sum(scores) / len(scores)
