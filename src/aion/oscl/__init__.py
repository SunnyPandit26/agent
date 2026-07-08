"""AION Operating System Control Layer (OSCL) public exports."""

from __future__ import annotations

from .accessibility import AccessibilityElement, AccessibilityManager
from .application import ApplicationManager
from .clipboard import ClipboardManager
from .dispatcher import InputDispatcher
from .display import DisplayManager, MonitorInfo
from .focus import FocusManager
from .keyboard import KeyboardManager
from .manager import OperatingSystemManager
from .module import OSCLModule, build_oscl_module
from .mouse import MouseManager
from .permissions import PermissionManager, PermissionPolicy
from .process import ProcessInfo, ProcessManager
from .safety import SafetyPolicy
from .window import WindowInfo, WindowManager

__all__ = [
    "AccessibilityElement",
    "AccessibilityManager",
    "ApplicationManager",
    "ClipboardManager",
    "InputDispatcher",
    "DisplayManager",
    "MonitorInfo",
    "FocusManager",
    "KeyboardManager",
    "OperatingSystemManager",
    "OSCLModule",
    "build_oscl_module",
    "MouseManager",
    "PermissionManager",
    "PermissionPolicy",
    "ProcessInfo",
    "ProcessManager",
    "SafetyPolicy",
    "WindowInfo",
    "WindowManager",
]
