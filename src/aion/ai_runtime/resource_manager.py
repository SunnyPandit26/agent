"""Resource Manager — continuously monitors system resources.

Tracks CPU, RAM, and GPU (if psutil / nvidia-smi available).
Prevents over-committing resources before loading a new model.
Falls back gracefully when monitoring libraries are absent.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from .models import ResourceSnapshot
from .settings import ResourceSettings


@dataclass(slots=True)
class ResourceManager:
    """Samples system metrics and enforces resource limits.

    Uses ``psutil`` when available; falls back to zero-values otherwise.
    GPU metrics use ``pynvml`` when available.
    """

    settings: ResourceSettings
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime.resources")
    )
    _latest: ResourceSnapshot = field(
        default_factory=ResourceSnapshot
    )
    _poll_task: asyncio.Task | None = field(default=None, init=False, repr=False)
    _psutil_available: bool = field(default=False, init=False, repr=False)
    _nvml_available: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            import psutil  # noqa: F401
            self._psutil_available = True
        except ImportError:
            self._logger.info(
                "psutil not installed — CPU/RAM metrics will report 0. "
                "Install psutil for real resource monitoring."
            )
        try:
            import pynvml  # noqa: F401
            self._nvml_available = True
        except ImportError:
            self._logger.debug("pynvml not installed — GPU metrics unavailable.")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Begin background resource polling."""
        if self._poll_task is not None and not self._poll_task.done():
            return
        self._poll_task = asyncio.create_task(
            self._poll_loop(), name="aion-resource-monitor"
        )
        self._logger.info(
            "Resource Manager started (interval=%.1fs)", self.settings.poll_interval_seconds
        )

    async def stop(self) -> None:
        """Stop background polling."""
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._logger.info("Resource Manager stopped.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def latest(self) -> ResourceSnapshot:
        """Return the most recently sampled resource snapshot."""
        return self._latest

    def sample_now(self) -> ResourceSnapshot:
        """Take an immediate synchronous sample (blocks briefly)."""
        snapshot = self._collect()
        self._latest = snapshot
        return snapshot

    def can_load_model(self, required_ram_mb: int, required_vram_mb: int) -> bool:
        """Return True if current resources allow loading a model."""
        snap = self._latest
        if snap.ram_percent >= self.settings.max_ram_usage_percent:
            self._logger.warning(
                "RAM usage %.1f%% >= limit %.1f%% — refusing model load",
                snap.ram_percent,
                self.settings.max_ram_usage_percent,
            )
            return False
        if snap.cpu_percent >= self.settings.max_cpu_usage_percent:
            self._logger.warning(
                "CPU usage %.1f%% >= limit %.1f%% — refusing model load",
                snap.cpu_percent,
                self.settings.max_cpu_usage_percent,
            )
            return False
        if snap.gpu_available and required_vram_mb > 0:
            remaining_vram = snap.gpu_vram_total_mb - snap.gpu_vram_used_mb
            if remaining_vram < required_vram_mb:
                self._logger.warning(
                    "Insufficient VRAM — required=%dMB available=%.0fMB",
                    required_vram_mb,
                    remaining_vram,
                )
                return False
        return True

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        try:
            while True:
                self._latest = self._collect()
                await asyncio.sleep(self.settings.poll_interval_seconds)
        except asyncio.CancelledError:
            pass
        except Exception:
            self._logger.exception("Resource polling loop crashed")

    def _collect(self) -> ResourceSnapshot:
        cpu = ram_used = ram_total = ram_pct = 0.0
        vram_used = vram_total = vram_pct = gpu_util = 0.0
        gpu_available = False

        if self._psutil_available:
            try:
                import psutil
                cpu = psutil.cpu_percent(interval=None)
                vm = psutil.virtual_memory()
                ram_used = vm.used / 1024 / 1024
                ram_total = vm.total / 1024 / 1024
                ram_pct = vm.percent
            except Exception:
                pass

        if self._nvml_available:
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                vram_used = mem.used / 1024 / 1024
                vram_total = mem.total / 1024 / 1024
                vram_pct = (mem.used / mem.total) * 100 if mem.total else 0.0
                gpu_util = float(util.gpu)
                gpu_available = True
            except Exception:
                pass

        return ResourceSnapshot(
            cpu_percent=cpu,
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            ram_percent=ram_pct,
            gpu_vram_used_mb=vram_used,
            gpu_vram_total_mb=vram_total,
            gpu_vram_percent=vram_pct,
            gpu_utilization_percent=gpu_util,
            gpu_available=gpu_available,
        )
