"""Clipboard interaction manager for OSCL."""

from __future__ import annotations

import ctypes
import sys

# Define ctypes prototypes for 64-bit pointer safety on Windows
if sys.platform == "win32":
    try:
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32

        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]

        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]

        kernel32.GlobalUnlock.restype = ctypes.c_bool
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]

        user32.OpenClipboard.restype = ctypes.c_bool
        user32.OpenClipboard.argtypes = [ctypes.c_void_p]

        user32.GetClipboardData.restype = ctypes.c_void_p
        user32.GetClipboardData.argtypes = [ctypes.c_uint]

        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]

        user32.EmptyClipboard.restype = ctypes.c_bool
        user32.EmptyClipboard.argtypes = []

        user32.CloseClipboard.restype = ctypes.c_bool
        user32.CloseClipboard.argtypes = []
    except Exception:
        pass


class ClipboardManager:
    """Read, write, clear clipboard, and track clipboard history."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"
        # Local fallback/history tracker
        self._history: list[str] = []
        self._local_value = ""

    def write_text(self, text: str) -> None:
        """Write string text to system clipboard."""
        self._local_value = text
        if not self._history or self._history[-1] != text:
            self._history.append(text)

        if self._is_windows:
            try:
                text_bytes = text.encode("utf-16le") + b"\x00\x00"
                # CF_UNICODETEXT = 13
                # GHND = 0x0042 (GMEM_MOVEABLE | GMEM_ZEROINIT)
                h_mem = ctypes.windll.kernel32.GlobalAlloc(0x0042, len(text_bytes))
                if h_mem:
                    ptr = ctypes.windll.kernel32.GlobalLock(h_mem)
                    if ptr:
                        ctypes.memmove(ptr, text_bytes, len(text_bytes))
                        ctypes.windll.kernel32.GlobalUnlock(h_mem)

                        if ctypes.windll.user32.OpenClipboard(None):
                            ctypes.windll.user32.EmptyClipboard()
                            ctypes.windll.user32.SetClipboardData(13, h_mem)
                            ctypes.windll.user32.CloseClipboard()
            except Exception:
                pass

    def read_text(self) -> str:
        """Read string text from system clipboard."""
        if self._is_windows:
            try:
                if ctypes.windll.user32.OpenClipboard(None):
                    # CF_UNICODETEXT = 13
                    h_data = ctypes.windll.user32.GetClipboardData(13)
                    if h_data:
                        ptr = ctypes.windll.kernel32.GlobalLock(h_data)
                        if ptr:
                            text = ctypes.wstring_at(ptr)
                            ctypes.windll.kernel32.GlobalUnlock(h_data)
                            ctypes.windll.user32.CloseClipboard()
                            return text
                    ctypes.windll.user32.CloseClipboard()
            except Exception:
                pass

        return self._local_value

    def clear(self) -> None:
        """Clear clipboard contents."""
        self._local_value = ""
        if self._is_windows:
            try:
                if ctypes.windll.user32.OpenClipboard(None):
                    ctypes.windll.user32.EmptyClipboard()
                    ctypes.windll.user32.CloseClipboard()
            except Exception:
                pass

    def get_history(self) -> list[str]:
        """Get list of past clipboard values in current process."""
        return list(self._history)
