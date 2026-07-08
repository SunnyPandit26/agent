"""AION AI Runtime — provider-agnostic model management layer.

The AI Runtime sits between the Brain and all AI models.
The Brain never knows model names, providers, or endpoints.
It only requests a *capability* (e.g. ``"chat"``, ``"coding"``).

Public surface::

    from aion.ai_runtime import AIRuntime, CapabilityRequest, InferenceResult
"""

from __future__ import annotations

from .models import (
    CapabilityRequest,
    InferenceResult,
    ModelCapability,
    ModelState,
)
from .manager import AIRuntime

__all__ = [
    "AIRuntime",
    "CapabilityRequest",
    "InferenceResult",
    "ModelCapability",
    "ModelState",
]
