"""Brain memory repository helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from ..memory.store import JsonMemoryStore
from .models import BrainRequest, BrainStateEntry, MemoryHit, BrainResponse


@dataclass(slots=True)
class BrainMemoryRepository:
    """Persistence helper around the shared memory store."""

    store: JsonMemoryStore | None

    def retrieve(self, request: BrainRequest) -> tuple[MemoryHit, ...]:
        if self.store is None:
            return ()

        hits: list[MemoryHit] = []
        query_tokens = self._tokenize(request.text)
        for entry in self.store.list():
            score = self._score(entry.key, entry.value, query_tokens)
            if score <= 0:
                continue
            hits.append(MemoryHit(key=entry.key, value=entry.value, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return tuple(hits[:12])

    def store_turn(self, request: BrainRequest, response: BrainResponse) -> tuple[str, ...]:
        if self.store is None:
            return ()

        updates = (
            self._dump_entry(
                BrainStateEntry(
                    conversation_id=request.conversation_id,
                    request_id=request.request_id,
                    text=request.text,
                    response_text=response.decision.response_text,
                    intent=response.intent.intent,
                )
            ),
            self._dump_entry({"request_id": str(request.request_id), "intent": response.intent.intent, "response": response.decision.response_text}),
        )
        self.store.add("brain.conversation", updates[0])
        self.store.add("brain.task.completed", updates[1])
        return updates

    def store_failure(self, request: BrainRequest, error: Exception) -> str:
        if self.store is None:
            return ""

        payload = json.dumps(
            {
                "request_id": str(request.request_id),
                "conversation_id": request.conversation_id,
                "text": request.text,
                "error": error.__class__.__name__,
                "message": str(error),
            },
            sort_keys=True,
        )
        self.store.add("brain.failure", payload)
        return payload

    def _tokenize(self, text: str) -> set[str]:
        return {token for token in text.lower().split() if token}

    def _score(self, key: str, value: str, query_tokens: set[str]) -> float:
        haystack = f"{key} {value}".lower()
        if not query_tokens:
            return 0.1
        overlap = sum(1 for token in query_tokens if token in haystack)
        if overlap == 0:
            return 0.0
        return min(1.0, 0.2 + (overlap / len(query_tokens)))

    def _dump_entry(self, payload: object) -> str:
        if isinstance(payload, BrainStateEntry):
            payload = asdict(payload)
        return json.dumps(payload, default=str, sort_keys=True)
