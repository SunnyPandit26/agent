"""Brain state management."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from dataclasses import field
from uuid import UUID

from .models import BrainRequest, BrainStateEntry


@dataclass(slots=True)
class BrainStateStore:
    """Tracks the active request and recent state entries."""

    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _active_request: UUID | None = field(default=None, init=False, repr=False)
    _history: list[BrainStateEntry] = field(default_factory=list, init=False, repr=False)

    @property
    def active_request(self) -> UUID | None:
        return self._active_request

    async def enter(self, request: BrainRequest) -> None:
        async with self._lock:
            self._active_request = request.request_id

    async def leave(self, entry: BrainStateEntry | None = None) -> None:
        async with self._lock:
            if entry is not None:
                self._history.append(entry)
            self._active_request = None

    async def cancel(self) -> None:
        async with self._lock:
            self._active_request = None

    def recent(self, limit: int = 10) -> tuple[BrainStateEntry, ...]:
        return tuple(self._history[-limit:])
