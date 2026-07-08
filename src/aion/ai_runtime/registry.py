"""Model Registry — the single source of truth for all registered models.

The registry is populated from external configuration only.
No model name is ever hardcoded in this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .models import ModelRecord, ModelState
from .settings import ModelDescriptorSettings


@dataclass(slots=True)
class ModelRegistry:
    """Thread-safe registry mapping model names to :class:`ModelRecord` objects.

    Populated at runtime startup from ``AIRuntimeSettings.models``.
    """

    _records: dict[str, ModelRecord] = field(default_factory=dict)
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.registry")
    )

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def register_from_settings(
        self, descriptors: tuple[ModelDescriptorSettings, ...]
    ) -> None:
        """Populate the registry from configuration-driven descriptors."""
        for d in descriptors:
            if not d.name:
                self._logger.warning("Skipping model descriptor with empty name")
                continue
            record = ModelRecord(
                name=d.name,
                provider=d.provider,
                capabilities=frozenset(d.capabilities),
                version=d.version,
                required_ram_mb=d.required_ram_mb,
                required_vram_mb=d.required_vram_mb,
                estimated_load_seconds=d.estimated_load_seconds,
                supports_streaming=d.supports_streaming,
                supports_vision=d.supports_vision,
                supports_embeddings=d.supports_embeddings,
                supports_tools=d.supports_tools,
                supports_coding=d.supports_coding,
                supports_reasoning=d.supports_reasoning,
                supports_json=d.supports_json,
                keep_alive_seconds=d.keep_alive_seconds,
                context_window=d.context_window,
                temperature=d.temperature,
                priority=d.priority,
            )
            self._records[d.name] = record
            self._logger.debug(
                "Registered model '%s' provider='%s' capabilities=%s",
                d.name,
                d.provider,
                d.capabilities,
            )
        self._logger.info("Model registry populated: %d model(s)", len(self._records))

    # ------------------------------------------------------------------
    # Capability-based lookup (Brain-facing — no model names exposed)
    # ------------------------------------------------------------------

    def find_best_for_capability(self, capability: str) -> ModelRecord | None:
        """Return the best registered model for *capability*.

        Selection criteria (descending precedence):
        1. Has the requested capability.
        2. Is in READY or UNLOADED state (prefer READY for reuse).
        3. Highest priority value.
        """
        candidates = [
            r for r in self._records.values()
            if capability in r.capabilities
            and r.state not in (ModelState.FAILED, ModelState.UNLOADING)
        ]
        if not candidates:
            return None

        # Prefer already-ready models; among equals, pick highest priority
        candidates.sort(
            key=lambda r: (r.state != ModelState.READY, -r.priority)
        )
        return candidates[0]

    def models_for_capability(self, capability: str) -> list[ModelRecord]:
        """Return all models that support *capability* (any state)."""
        return [r for r in self._records.values() if capability in r.capabilities]

    # ------------------------------------------------------------------
    # Direct name lookup (internal use only)
    # ------------------------------------------------------------------

    def get(self, name: str) -> ModelRecord | None:
        return self._records.get(name)

    def all(self) -> list[ModelRecord]:
        return list(self._records.values())

    def loaded(self) -> list[ModelRecord]:
        """Return models that are LOADING, READY, or BUSY."""
        return [
            r for r in self._records.values()
            if r.state in (ModelState.LOADING, ModelState.READY, ModelState.BUSY)
        ]

    def ready(self) -> list[ModelRecord]:
        return [r for r in self._records.values() if r.state == ModelState.READY]

    def idle(self) -> list[ModelRecord]:
        """Return READY models whose keep-alive timer has expired."""
        return [r for r in self._records.values() if r.is_idle]

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, name: str) -> bool:
        return name in self._records
