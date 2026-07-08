"""UI package for AION."""

from __future__ import annotations

from .locator import UIElement, UIQuery
from .manager import UIAutomationManager
from .module import UIAutomationModule, build_ui_module

__all__ = [
    "UIElement",
    "UIQuery",
    "UIAutomationManager",
    "UIAutomationModule",
    "build_ui_module",
]
