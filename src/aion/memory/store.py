"""Durable memory storage for AION."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """Represents one durable memory record."""

    key: str
    value: str
    created_at: str

    @classmethod
    def create(cls, key: str, value: str) -> "MemoryEntry":
        """Create a memory entry stamped with the current UTC time."""

        return cls(key=key, value=value, created_at=datetime.now(timezone.utc).isoformat())


class JsonMemoryStore:
    """Simple JSON-backed memory store."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def add(self, key: str, value: str) -> MemoryEntry:
        """Add a memory entry and persist it to disk."""

        entries = self._read_all()
        entry = MemoryEntry.create(key, value)
        entries.append(entry)
        self._write_all(entries)
        return entry

    def list(self) -> list[MemoryEntry]:
        """Return all stored memory entries."""

        return self._read_all()

    def find(self, key: str) -> list[MemoryEntry]:
        """Return all entries that match the requested key."""

        return [entry for entry in self._read_all() if entry.key == key]

    def _read_all(self) -> list[MemoryEntry]:
        if not self._path.exists():
            return []
        raw_entries = json.loads(self._path.read_text(encoding="utf-8"))
        return [MemoryEntry(**entry) for entry in raw_entries]

    def _write_all(self, entries: list[MemoryEntry]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(entry) for entry in entries]
        self._path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
