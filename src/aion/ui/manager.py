"""Central Manager facade coordinating all components of the AION UI Automation Layer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import UUID

from ..core.event_bus import Event, EventBus
from ..oscl.manager import OperatingSystemManager
from .interaction import ClickEngine, InteractionEngine, NavigationEngine, ScrollingEngine, TypingEngine, WaitingEngine
from .locator import AccessibilityLocator, OCRLocator, ScreenCoordinateMapper, UIElement, UIElementLocator, UIQuery, VisualLocator, WindowLocator
from .recovery import RecoveryEngine, RetryEngine
from .screen import OCRIntegrationLayer, ScreenshotEngine
from .session import UISession, UISessionManager
from .state import UIStateTracker


class UIAutomationManager:
    """The central unified interface for all graphical user interface automation."""

    def __init__(
        self,
        os_manager: OperatingSystemManager,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._os_manager = os_manager
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.ui.manager")

        # 1. Initialize Sessions & Telemetry
        self.session_manager = UISessionManager(logger=self._logger)

        # 2. Screen & OCR Components
        self.screenshot_engine = ScreenshotEngine(logger=self._logger)
        self.ocr_layer = OCRIntegrationLayer(logger=self._logger)

        # 3. Locators
        self.screen_mapper = ScreenCoordinateMapper(self._os_manager)
        self.window_locator = WindowLocator(self._os_manager)
        self.accessibility_locator = AccessibilityLocator(self._os_manager)
        self.visual_locator = VisualLocator(self._os_manager, logger=self._logger)
        self.ocr_locator = OCRLocator(self._os_manager)
        self.element_locator = UIElementLocator(
            os_manager=self._os_manager,
            accessibility_locator=self.accessibility_locator,
            visual_locator=self.visual_locator,
            ocr_locator=self.ocr_locator,
        )

        # 4. State Tracking
        self.state_tracker = UIStateTracker(self._os_manager, self._event_bus, self._logger)

        # 5. Recovery & Retry Engines
        self.retry_engine = RetryEngine(self._event_bus, self._logger)
        self.recovery_engine = RecoveryEngine(
            os_manager=self._os_manager,
            element_locator=self.element_locator,
            event_bus=self._event_bus,
            logger=self._logger,
        )

        # 6. Interaction Engines
        self.click_engine = ClickEngine(self._os_manager)
        self.typing_engine = TypingEngine(self._os_manager)
        self.scrolling_engine = ScrollingEngine(self._os_manager)
        self.waiting_engine = WaitingEngine(
            window_locator=self.window_locator,
            element_locator=self.element_locator,
            ocr_locator=self.ocr_layer,
            screenshot_engine=self.screenshot_engine,
        )
        self.navigation_engine = NavigationEngine(self._os_manager)

        self.interaction_engine = InteractionEngine(
            os_manager=self._os_manager,
            click_engine=self.click_engine,
            typing_engine=self.typing_engine,
            scrolling_engine=self.scrolling_engine,
            waiting_engine=self.waiting_engine,
            navigation_engine=self.navigation_engine,
            event_bus=self._event_bus,
            logger=self._logger,
        )

        self._last_click: dict[str, Any] | None = None
        self._last_screenshot: str | None = None

    async def get_active_or_new_session(self) -> UISession:
        """Retrieve the current active session or bootstrap a new one."""
        session = self.session_manager.get_active_session()
        if not session:
            session = self.session_manager.create_session()
        return session

    async def find_element(self, hwnd: int, query: UIQuery) -> UIElement:
        """Find an element in a window using retries, recovery, and events."""
        session = await self.get_active_or_new_session()

        async def locate_task() -> UIElement:
            elems = self.element_locator.locate_elements(hwnd, query)
            if not elems:
                # Trigger Recovery Strategy
                recovered = await self.recovery_engine.recover_element(hwnd, query)
                if recovered:
                    return recovered
                raise ValueError(f"Element not found with query: {query}")
            return elems[0]

        try:
            elem = await self.retry_engine.execute_with_retry(locate_task)
            session.focused_element_id = elem.id
            if self._event_bus:
                await self._event_bus.publish(
                    Event(
                        name="ElementFound",
                        payload={"element_id": elem.id, "name": elem.name, "bounds": elem.bounds},
                        source="ui_automation_manager",
                    )
                )
            return elem
        except Exception as e:
            if self._event_bus:
                await self._event_bus.publish(
                    Event(
                        name="ElementMissing",
                        payload={"query": str(query), "error": str(e)},
                        source="ui_automation_manager",
                    )
                )
            raise

    async def execute_interaction(self, action_type: str, target: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute a UI interaction and track click/screenshot telemetry."""
        session = await self.get_active_or_new_session()

        # Track last click details
        if "click" in action_type and isinstance(target, UIElement):
            self._last_click = {
                "element_id": target.id,
                "element_name": target.name,
                "bounds": target.bounds,
                "action_type": action_type,
            }

        res = await self.interaction_engine.perform_action(action_type, target, *args, **kwargs)

        # Log to active session
        session.log_interaction(action_type, {"args": args, "kwargs": kwargs}, "success")

        # Sync active window state
        focused = self.window_locator.get_focused_window()
        if focused:
            session.active_window_hwnd = focused.hwnd

        return res

    async def capture_screenshot(self, target_dir: Path, filename: str = "screenshot.png") -> Path:
        """Capture a fullscreen snapshot and record it in active session."""
        session = await self.get_active_or_new_session()
        dest = target_dir / filename
        path = self.screenshot_engine.capture_fullscreen(dest)
        self._last_screenshot = str(path)
        session.last_screenshot_path = str(path)

        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="ScreenshotCaptured",
                    payload={"path": str(path)},
                    source="ui_automation_manager",
                )
            )

        return path

    async def perform_ocr(self, image_path: Path) -> list[Any]:
        """OCR image path and trigger event notifications."""
        words = self.ocr_layer.extract_text(image_path)

        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="OCRCompleted",
                    payload={"word_count": len(words), "image_path": str(image_path)},
                    source="ui_automation_manager",
                )
            )

        return words

    def get_diagnostics(self) -> dict[str, Any]:
        """Compile live diagnostics detailing state, locators, and execution queues."""
        focused = self.window_locator.get_focused_window()
        snap = self.state_tracker.get_last_snapshot()

        # Gather dummy/live elements for diagnostics
        detected_elements = []
        if focused:
            elements = self.element_locator.locate_elements(focused.hwnd, UIQuery(role="Button"))
            detected_elements = [
                {"name": e.name, "role": e.role, "bounds": e.bounds} for e in elements
            ]

        session = self.session_manager.get_active_session()

        return {
            "focused_window": {
                "hwnd": focused.hwnd if focused else None,
                "title": focused.title if focused else "",
                "pid": focused.pid if focused else None,
            },
            "detected_elements": detected_elements,
            "last_click": self._last_click,
            "last_screenshot": self._last_screenshot,
            "ocr_status": "active" if self.ocr_layer is not None else "degraded",
            "interaction_queue": {
                "history_length": len(session.interaction_history) if session else 0,
                "last_action": session.interaction_history[-1] if session and session.interaction_history else None,
            },
        }
