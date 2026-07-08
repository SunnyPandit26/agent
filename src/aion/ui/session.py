"""Session management for AION UI Automation Layer."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4


@dataclass(slots=True)
class UISession:
    """Represents an active UI automation session, tracking state and history."""

    session_id: UUID = field(default_factory=uuid4)
    start_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    active_window_hwnd: int | None = None
    focused_element_id: str | None = None
    last_screenshot_path: str | None = None
    interaction_history: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)

    def log_interaction(self, action_type: str, params: dict[str, Any], result: str) -> None:
        """Append an interaction entry to the history log."""
        self.interaction_history.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action_type,
            "params": params,
            "result": result,
        })


class UISessionManager:
    """Manages creation, retrieval, tracking, and teardown of UISessions."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.ui.session")
        self._sessions: dict[UUID, UISession] = {}
        self._active_session_id: UUID | None = None

    def create_session(self) -> UISession:
        """Create and register a new UI automation session."""
        session = UISession()
        self._sessions[session.session_id] = session
        self._active_session_id = session.session_id
        self._logger.info("Created new UI automation session: %s", session.session_id)
        return session

    def get_session(self, session_id: UUID) -> UISession | None:
        """Get a session by its UUID."""
        return self._sessions.get(session_id)

    def get_active_session(self) -> UISession | None:
        """Get the currently active session."""
        if self._active_session_id is None:
            return None
        return self.get_session(self._active_session_id)

    def end_session(self, session_id: UUID) -> None:
        """End and clean up a UI automation session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            if self._active_session_id == session_id:
                self._active_session_id = None
            self._logger.info("Ended UI automation session: %s", session_id)
