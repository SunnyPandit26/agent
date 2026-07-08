"""Context builder for the AION brain."""

from __future__ import annotations

from dataclasses import dataclass

from ..config.settings import RuntimeSettings
from ..memory.store import JsonMemoryStore
from .models import BrainRequest, ContextSnapshot, IntentResult, MemoryHit


@dataclass(slots=True)
class ContextBuilder:
    """Builds a normalized context snapshot for reasoning."""

    settings: RuntimeSettings
    memory_store: JsonMemoryStore | None

    def build(self, request: BrainRequest, intent: IntentResult, memory_hits: tuple[MemoryHit, ...]) -> ContextSnapshot:
        recent_messages = self._load_texts("brain.conversation")
        preferences = self._load_texts("brain.preference")
        past_tasks = self._load_texts("brain.task.completed")
        failures = self._load_texts("brain.failure")
        project_state = self._load_texts("brain.project.state")
        summary = self._build_summary(request, intent, memory_hits)

        return ContextSnapshot(
            request=request,
            intent=intent,
            recent_messages=recent_messages,
            preferences=preferences,
            past_tasks=past_tasks,
            failures=failures,
            project_state=project_state,
            memory_hits=memory_hits,
            summary=summary,
        )

    def _load_texts(self, key: str) -> tuple[str, ...]:
        if self.memory_store is None:
            return ()
        return tuple(entry.value for entry in self.memory_store.find(key))

    def _build_summary(self, request: BrainRequest, intent: IntentResult, memory_hits: tuple[MemoryHit, ...]) -> str:
        memory_count = len(memory_hits)
        return (
            f"source={request.source.value} intent={intent.intent} confidence={intent.confidence:.2f} "
            f"memory_hits={memory_count} conversation={request.conversation_id}"
        )
