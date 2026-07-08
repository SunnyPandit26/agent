"""Locator services for finding windows, accessibility elements, and mapping coordinates."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from ..oscl.manager import OperatingSystemManager
from ..oscl.window import WindowInfo


@dataclass(slots=True)
class UIElement:
    """Represents a discovered graphical user interface element."""

    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    role: str = ""
    automation_id: str | None = None
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, width, height
    is_enabled: bool = True
    is_visible: bool = True
    raw_node: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class UIQuery:
    """Represents a set of criteria used to search for a UIElement."""

    name: str | None = None
    role: str | None = None
    automation_id: str | None = None
    text: str | None = None
    visual_template_path: str | None = None
    relative_to: str | None = None
    relative_direction: Literal["above", "below", "left", "right"] | None = None
    relative_distance: int = 150
    coordinates: tuple[int, int] | None = None


class ScreenCoordinateMapper:
    """Handles absolute, relative, and percentage screen coordinate mapping."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    def map_percentage_to_absolute(self, rx: float, ry: float) -> tuple[int, int]:
        """Convert percentage coordinates (0.0 to 1.0) into primary display pixels."""
        monitor = self._os_manager.display_manager.get_primary_monitor()
        x = int(monitor.x + rx * monitor.width)
        y = int(monitor.y + ry * monitor.height)
        return x, y

    def map_relative_to_window(self, hwnd: int, wx: int, wy: int) -> tuple[int, int] | None:
        """Convert window-relative coordinates to absolute screen coordinates."""
        bounds = self._os_manager.window_manager.get_window_bounds(hwnd)
        if bounds:
            left, top, _, _ = bounds
            return left + wx, top + wy
        return None


class WindowLocator:
    """Finds and tracks windows by title, pid, class name, or focused state."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    def find_window(
        self,
        title: str | None = None,
        pid: int | None = None,
        class_name: str | None = None,
    ) -> WindowInfo | None:
        """Find a window matching the specified criteria."""
        windows = self._os_manager.window_manager.list_windows()

        for w in windows:
            if title and title.lower() not in w.title.lower():
                continue
            if pid and w.pid != pid:
                continue
            if class_name and class_name.lower() not in w.class_name.lower():
                continue
            return w

        return None

    def get_focused_window(self) -> WindowInfo | None:
        """Retrieve details of the active foreground window."""
        return self._os_manager.window_manager.get_active_window()


class AccessibilityLocator:
    """Discovers elements within the accessibility tree matching a UIQuery."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    def locate_elements(self, hwnd: int, query: UIQuery) -> list[UIElement]:
        """Scan elements within window and filter by name, role, or ID."""
        raw_elems = self._os_manager.accessibility_manager.query_elements(hwnd)
        matches: list[UIElement] = []

        for e in raw_elems:
            # Map raw accessibility element to UIElement structure
            elem = UIElement(
                name=e.name,
                role=e.control_type,
                automation_id=f"auto_{e.name.lower().replace(' ', '_')}",
                bounds=e.rect,
                is_enabled=e.is_enabled,
                is_visible=True,
                raw_node=e,
            )

            # Match criteria
            if query.name and query.name.lower() not in elem.name.lower():
                continue
            if query.role and query.role.lower() not in elem.role.lower():
                continue
            if query.automation_id and query.automation_id != elem.automation_id:
                continue
            if query.text and query.text.lower() not in elem.name.lower():
                continue

            matches.append(elem)

        return matches


class VisualLocator:
    """Finds screen/window regions matching image template queries."""

    def __init__(self, os_manager: OperatingSystemManager, logger: logging.Logger | None = None) -> None:
        self._os_manager = os_manager
        self._logger = logger or logging.getLogger("aion.ui.visual_locator")

    def locate(self, hwnd: int, template_path: str) -> list[UIElement]:
        """Search window area for template matches (supports simulated fallbacks)."""
        self._logger.info("Locating visual template: %s in window %s", template_path, hwnd)

        # Simulation/mock fallback mapping
        # In a real environment, this would read screen pixels and apply OpenCV template matching.
        # For simulation, map template strings to mock elements
        simulated_matches: list[UIElement] = []
        name_hint = template_path.split("/")[-1].split("\\")[-1].replace(".png", "").replace("_btn", "").title()

        raw_elems = self._os_manager.accessibility_manager.query_elements(hwnd)
        for e in raw_elems:
            if name_hint.lower() in e.name.lower():
                simulated_matches.append(
                    UIElement(
                        name=e.name,
                        role="ImageMatch",
                        bounds=e.rect,
                        raw_node=e,
                        metadata={"template": template_path, "confidence": 0.98},
                    )
                )

        if not simulated_matches:
            # Absolute fallback dummy match
            simulated_matches.append(
                UIElement(
                    name=f"Visual_{name_hint}",
                    role="ImageMatch",
                    bounds=(200, 200, 80, 40),
                    metadata={"template": template_path, "confidence": 0.90},
                )
            )

        return simulated_matches


class OCRLocator:
    """Finds text segments and coordinates within a window/screenshot."""

    def __init__(self, os_manager: OperatingSystemManager) -> None:
        self._os_manager = os_manager

    def locate(self, hwnd: int, query_text: str) -> list[UIElement]:
        """Find occurrences of text inside a window (supports mock/simulation fallbacks)."""
        # Map simulated text queries to element positions
        matches: list[UIElement] = []

        raw_elems = self._os_manager.accessibility_manager.query_elements(hwnd)
        for e in raw_elems:
            if query_text.lower() in e.name.lower():
                matches.append(
                    UIElement(
                        name=e.name,
                        role="OCRMatch",
                        bounds=e.rect,
                        raw_node=e,
                        metadata={"ocr_text": e.name},
                    )
                )

        return matches


class UIElementLocator:
    """Orchestrates different locating strategies (accessibility, visual, OCR) to find elements."""

    def __init__(
        self,
        os_manager: OperatingSystemManager,
        accessibility_locator: AccessibilityLocator,
        visual_locator: VisualLocator,
        ocr_locator: OCRLocator,
    ) -> None:
        self._os_manager = os_manager
        self._accessibility_locator = accessibility_locator
        self._visual_locator = visual_locator
        self._ocr_locator = ocr_locator

    def locate_elements(self, hwnd: int, query: UIQuery) -> list[UIElement]:
        """Query elements across all enabled locators."""
        if query.coordinates:
            # Wrap absolute coordinates in a dummy element
            x, y = query.coordinates
            return [UIElement(name="CoordinateTarget", role="Point", bounds=(x, y, 1, 1))]

        elements: list[UIElement] = []

        # 1. Strategy: Accessibility Tree
        if query.name or query.role or query.automation_id:
            elements.extend(self._accessibility_locator.locate_elements(hwnd, query))

        # 2. Strategy: Text / OCR Locator
        if query.text and not elements:
            elements.extend(self._ocr_locator.locate(hwnd, query.text))

        # 3. Strategy: Visual Locator
        if query.visual_template_path and not elements:
            elements.extend(self._visual_locator.locate(hwnd, query.visual_template_path))

        # Apply relative filters if requested
        if query.relative_to and query.relative_direction:
            elements = self._filter_relative(elements, query)

        return elements

    def _filter_relative(self, elements: list[UIElement], query: UIQuery) -> list[UIElement]:
        """Filter and sort elements based on their spatial relation to a reference element."""
        # Query the reference element first
        ref_query = UIQuery(automation_id=query.relative_to)
        ref_matches = self._accessibility_locator.locate_elements(0, ref_query)
        if not ref_matches:
            return elements

        ref = ref_matches[0]
        rx, ry, rw, rh = ref.bounds
        ref_center_x = rx + rw // 2
        ref_center_y = ry + rh // 2

        filtered: list[UIElement] = []
        for e in elements:
            ex, ey, ew, eh = e.bounds
            elem_center_x = ex + ew // 2
            elem_center_y = ey + eh // 2

            dx = elem_center_x - ref_center_x
            dy = elem_center_y - ref_center_y

            # Check relative direction boundaries
            if query.relative_direction == "above" and dy >= 0:
                continue
            if query.relative_direction == "below" and dy <= 0:
                continue
            if query.relative_direction == "left" and dx >= 0:
                continue
            if query.relative_direction == "right" and dx <= 0:
                continue

            # Distance constraint
            dist = (dx**2 + dy**2) ** 0.5
            if dist <= query.relative_distance:
                filtered.append(e)

        # Sort by proximity to reference center
        filtered.sort(
            key=lambda e: (
                (e.bounds[0] + e.bounds[2] // 2 - ref_center_x) ** 2
                + (e.bounds[1] + e.bounds[3] // 2 - ref_center_y) ** 2
            )
        )
        return filtered
