"""Retry and Recovery engines for resilient UI interaction and automatic fallback execution."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, TypeVar

from ..core.event_bus import Event, EventBus
from ..oscl.manager import OperatingSystemManager
from .locator import UIElement, UIElementLocator, UIQuery

T = TypeVar("T")


class RetryEngine:
    """Retries failed UI locator or interaction tasks with backoff delays."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.ui.retry_engine")

    async def execute_with_retry(
        self,
        func: Callable[[], Any] | Callable[[], asyncio.Future[Any]],
        max_retries: int = 3,
        initial_delay: float = 0.5,
        backoff_multiplier: float = 2.0,
    ) -> Any:
        """Run target task function with exponential backoff on errors."""
        delay = initial_delay
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func()  # type: ignore
                else:
                    return func()
            except Exception as e:
                last_error = e
                self._logger.warning("Attempt %s/%s failed with error: %s", attempt, max_retries, e)

                if attempt < max_retries:
                    # Fire RetryStarted event
                    if self._event_bus:
                        await self._event_bus.publish(
                            Event(
                                name="RetryStarted",
                                payload={
                                    "attempt": attempt,
                                    "max_retries": max_retries,
                                    "next_delay": delay,
                                    "error": str(e),
                                },
                                source="ui_retry_engine",
                            )
                        )
                    await asyncio.sleep(delay)
                    delay *= backoff_multiplier

        raise RuntimeError(f"Operation failed after {max_retries} attempts.") from last_error


class RecoveryEngine:
    """Orchestrates automatic fallback strategies to restore lost UI contexts."""

    def __init__(
        self,
        os_manager: OperatingSystemManager,
        element_locator: UIElementLocator,
        event_bus: EventBus | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._os_manager = os_manager
        self._element_locator = element_locator
        self._event_bus = event_bus
        self._logger = logger or logging.getLogger("aion.ui.recovery_engine")

    async def recover_active_window(self, expected_title: str) -> bool:
        """Attempt to restore and re-focus the targeted application window."""
        self._logger.info("Attempting window recovery for: %s", expected_title)
        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="RecoveryTriggered",
                    payload={"recovery_type": "window_focus", "expected_title": expected_title},
                    source="ui_recovery_engine",
                )
            )

        win = self._os_manager.window_manager.find_windows(expected_title)
        if win:
            hwnd = win[0].hwnd
            self._os_manager.window_manager.restore_window(hwnd)
            await self._os_manager.focus_window(hwnd)
            return True

        return False

    async def recover_element(self, hwnd: int, query: UIQuery) -> UIElement | None:
        """Attempt alternative strategies to locate a missing UI element."""
        self._logger.info("Attempting element recovery for query name=%s", query.name)
        if self._event_bus:
            await self._event_bus.publish(
                Event(
                    name="RecoveryTriggered",
                    payload={"recovery_type": "alternative_locators", "query": str(query)},
                    source="ui_recovery_engine",
                )
            )

        # Fallback Strategy 1: If searching by Automation ID, fall back to name-based accessibility search
        if query.automation_id and not query.name:
            fallback_query = UIQuery(name=query.automation_id.replace("auto_", "").replace("_", " "))
            elems = self._element_locator.locate_elements(hwnd, fallback_query)
            if elems:
                self._logger.info("Recovered element using accessibility name fallback: %s", elems[0].name)
                return elems[0]

        # Fallback Strategy 2: Text search using OCR
        if query.name:
            ocr_query = UIQuery(text=query.name)
            elems = self._element_locator.locate_elements(hwnd, ocr_query)
            if elems:
                self._logger.info("Recovered element using OCR text fallback: %s", elems[0].name)
                return elems[0]

        return None
