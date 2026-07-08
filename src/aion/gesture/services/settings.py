"""Gesture engine settings — all configuration-driven, defined inline in config.settings.

This module re-exports the gesture settings classes from config.settings so that
intra-package imports use a local path without creating circular dependencies.
"""

from __future__ import annotations

from ...config.settings import (
    GestureActionSettings,
    GestureDynamicSettings,
    GestureSettings,
    GestureStaticSettings,
    GestureTrackingSettings,
)

__all__ = [
    "GestureActionSettings",
    "GestureDynamicSettings",
    "GestureSettings",
    "GestureStaticSettings",
    "GestureTrackingSettings",
]
