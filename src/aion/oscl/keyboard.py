"""Keyboard event, typing, shortcut, and state tracking manager for OSCL."""

from __future__ import annotations

import ctypes
import sys
import time

from .clipboard import ClipboardManager


class KeyboardManager:
    """Control system keystrokes, shortcuts, key combinations, and text entry."""

    # Virtual-Key codes mapping for common keys on Windows
    VK_MAP = {
        "ctrl": 0x11,
        "shift": 0x10,
        "alt": 0x12,
        "win": 0x5B,
        "enter": 0x0D,
        "backspace": 0x08,
        "tab": 0x09,
        "escape": 0x1B,
        "space": 0x20,
        "delete": 0x2E,
        "up": 0x26,
        "down": 0x28,
        "left": 0x25,
        "right": 0x27,
    }

    def __init__(self, clipboard_manager: ClipboardManager | None = None) -> None:
        self._is_windows = sys.platform == "win32"
        self._clipboard = clipboard_manager or ClipboardManager()
        # Keep track of keys currently pressed down (for state tracking)
        self._pressed_keys: set[str] = set()

    def press_key(self, key: str) -> None:
        """Hold down a key."""
        key_lower = key.lower()
        self._pressed_keys.add(key_lower)

        if self._is_windows:
            vk = self._get_vk_code(key_lower)
            if vk:
                try:
                    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
                except Exception:
                    pass

    def release_key(self, key: str) -> None:
        """Release a key that was held down."""
        key_lower = key.lower()
        self._pressed_keys.discard(key_lower)

        if self._is_windows:
            vk = self._get_vk_code(key_lower)
            if vk:
                try:
                    # KEYEVENTF_KEYUP = 0x0002
                    ctypes.windll.user32.keybd_event(vk, 0, 0x0002, 0)
                except Exception:
                    pass

    def shortcut(self, keys: list[str]) -> None:
        """Press a combination of keys and release them in reverse order."""
        for k in keys:
            self.press_key(k)
            time.sleep(0.01)
        for k in reversed(keys):
            self.release_key(k)
            time.sleep(0.01)

    def type_text(self, text: str) -> None:
        """Type text string by sending character keystrokes."""
        if not self._is_windows:
            return

        for char in text:
            try:
                res = ctypes.windll.user32.VkKeyScanW(ord(char))
                if res != -1:
                    vk = res & 0xFF
                    shift_needed = bool(res & 0x100)

                    if shift_needed:
                        self.press_key("shift")

                    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
                    time.sleep(0.005)
                    ctypes.windll.user32.keybd_event(vk, 0, 0x0002, 0)

                    if shift_needed:
                        self.release_key("shift")
                    time.sleep(0.005)
            except Exception:
                pass

    def clipboard_paste(self, text: str) -> None:
        """Set the clipboard text and send Ctrl+V shortcut to paste it."""
        self._clipboard.write_text(text)
        time.sleep(0.05)
        self.shortcut(["ctrl", "v"])

    def get_pressed_keys(self) -> list[str]:
        """Get the list of keys currently tracked as pressed down."""
        return list(self._pressed_keys)

    def _get_vk_code(self, key: str) -> int | None:
        """Helper to resolve virtual key code from string name or raw character."""
        if key in self.VK_MAP:
            return self.VK_MAP[key]

        if len(key) == 1:
            return ord(key.upper())

        return None
