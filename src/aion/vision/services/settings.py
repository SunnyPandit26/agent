"""Vision settings — re-exported from config.settings to avoid circular imports.

The source of truth for all vision settings dataclasses lives in
``aion.config.settings`` so that RuntimeSettings can embed VisionSettings
without any cross-package dependency chain.

Import from here within the vision package for locality; import from
config.settings when you need RuntimeSettings-level access.
"""

from __future__ import annotations

from ...config.settings import (
    CameraSettings,
    DetectionSettings,
    PipelineSettings,
    VisionSettings,
)

__all__ = [
    "CameraSettings",
    "DetectionSettings",
    "PipelineSettings",
    "VisionSettings",
]
