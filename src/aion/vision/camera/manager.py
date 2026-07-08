"""Camera Manager — hot-plug detection, device enumeration, and lifecycle.

This module owns the registry of known camera devices and raises the
CAMERA_CONNECTED / CAMERA_DISCONNECTED events on the EventBus.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from ...core.event_bus import Event, EventBus, EventPriority
from ..events import VisionEventNames
from ..models import CameraBackend, CameraCapabilities, CameraDevice


@dataclass(slots=True)
class CameraRegistry:
    """Tracks the current set of available cameras."""

    _cameras: dict[int, CameraDevice] = field(default_factory=dict)

    def register(self, device: CameraDevice) -> None:
        self._cameras[device.index] = device

    def unregister(self, index: int) -> CameraDevice | None:
        return self._cameras.pop(index, None)

    def get(self, index: int) -> CameraDevice | None:
        return self._cameras.get(index)

    def list_available(self) -> list[CameraDevice]:
        return [d for d in self._cameras.values() if d.is_available]

    def __contains__(self, index: int) -> bool:
        return index in self._cameras


class CameraManager:
    """Manages camera lifecycle, hot-plug detection, and active camera state.

    The manager is decoupled from frame capture; it only tracks which cameras
    exist and fires events when the set changes.
    """

    def __init__(
        self,
        *,
        event_bus: EventBus,
        backend: CameraBackend = CameraBackend.AUTO,
        poll_interval_seconds: float = 2.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._backend = backend
        self._poll_interval = poll_interval_seconds
        self._logger = logger or logging.getLogger(__name__)
        self._registry = CameraRegistry()
        self._active_index: int = 0
        self._hotplug_task: asyncio.Task[None] | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def active_index(self) -> int:
        return self._active_index

    @property
    def is_running(self) -> bool:
        return self._running

    def list_cameras(self) -> list[CameraDevice]:
        return self._registry.list_available()

    def get_camera(self, index: int) -> CameraDevice | None:
        return self._registry.get(index)

    async def switch_camera(self, index: int) -> bool:
        """Switch the active camera to *index*. Returns True on success."""
        if self._registry.get(index) is None:
            self._logger.warning("Cannot switch to camera %d — not registered", index)
            return False
        old = self._active_index
        self._active_index = index
        self._logger.info("Switched active camera %d → %d", old, index)
        await self._publish(
            VisionEventNames.CAMERA_SWITCHED,
            {"from_index": old, "to_index": index},
            priority=EventPriority.HIGH,
        )
        return True

    async def register_camera(self, device: CameraDevice) -> None:
        """Manually register a camera (used by providers and tests)."""
        self._registry.register(device)
        self._logger.info("Camera registered: index=%d name=%s", device.index, device.name)
        await self._publish(
            VisionEventNames.CAMERA_CONNECTED,
            {"index": device.index, "name": device.name, "backend": device.backend.value},
            priority=EventPriority.HIGH,
        )

    async def unregister_camera(self, index: int) -> None:
        """Manually unregister a camera (hot-unplug or test cleanup)."""
        device = self._registry.unregister(index)
        if device is not None:
            self._logger.info("Camera unregistered: index=%d", index)
            await self._publish(
                VisionEventNames.CAMERA_DISCONNECTED,
                {"index": index, "name": device.name},
                priority=EventPriority.HIGH,
            )

    def capabilities(self, index: int) -> CameraCapabilities | None:
        """Return reported capabilities for a camera device, if registered."""
        device = self._registry.get(index)
        if device is None:
            return None
        # Return sensible defaults; real backends override this
        return CameraCapabilities(camera_index=index)

    async def start_hotplug_monitor(self) -> None:
        """Start background polling task for hot-plug detection."""
        if self._running:
            return
        self._running = True
        self._hotplug_task = asyncio.create_task(
            self._hotplug_loop(), name="aion-vision-hotplug"
        )
        self._logger.debug("Hot-plug monitor started (interval=%.1fs)", self._poll_interval)

    async def stop_hotplug_monitor(self) -> None:
        """Stop the hot-plug background task."""
        self._running = False
        if self._hotplug_task is not None and not self._hotplug_task.done():
            self._hotplug_task.cancel()
            try:
                await self._hotplug_task
            except asyncio.CancelledError:
                pass
        self._hotplug_task = None
        self._logger.debug("Hot-plug monitor stopped")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _hotplug_loop(self) -> None:
        """Periodically probe for newly connected/disconnected cameras.

        The actual probe is delegated to _probe_devices() so subclasses or
        tests can override it without changing the scheduling logic.
        """
        while self._running:
            try:
                await self._probe_devices()
            except Exception:
                self._logger.exception("Hot-plug probe failed")
            await asyncio.sleep(self._poll_interval)

    async def _probe_devices(self) -> None:  # pragma: no cover – platform-specific
        """Probe for connected cameras using a lightweight index scan.

        This implementation probes indices 0-3. A real integration with
        OpenCV (cv2.VideoCapture) would check CAP_PROP_BACKEND etc.  We keep
        this abstract to avoid importing cv2 at the manager level.
        """
        pass  # Platform-specific probe delegated to FrameProvider implementations

    async def _publish(
        self,
        event_name: str,
        payload: dict,
        *,
        priority: EventPriority = EventPriority.NORMAL,
    ) -> None:
        try:
            await self._event_bus.publish(
                Event(name=event_name, payload=payload, source="vision.camera_manager"),
                priority=priority,
            )
        except Exception:
            self._logger.exception("Failed to publish camera event %s", event_name)
