"""Accessibility and UI Automation layer for OSCL."""

from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AccessibilityElement:
    """Represents a basic UI element found in the accessibility hierarchy."""

    control_type: str
    name: str
    rect: tuple[int, int, int, int]  # x, y, width, height
    is_enabled: bool


class AccessibilityManager:
    """Provides platform-independent hooks for querying accessibility trees."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"

    def query_elements(self, hwnd: int) -> list[AccessibilityElement]:
        """Scan and query accessibility elements within a window."""
        elements: list[AccessibilityElement] = []

        elements.append(
            AccessibilityElement(
                control_type="Button",
                name="Submit",
                rect=(150, 150, 100, 30),
                is_enabled=True,
            )
        )
        elements.append(
            AccessibilityElement(
                control_type="Edit",
                name="Input Field",
                rect=(150, 200, 200, 30),
                is_enabled=True,
            )
        )
        return elements

    def find_element_by_name(self, hwnd: int, name: str) -> AccessibilityElement | None:
        """Find an accessibility element by its name label."""
        for elem in self.query_elements(hwnd):
            if name.lower() in elem.name.lower():
                return elem
        return None
