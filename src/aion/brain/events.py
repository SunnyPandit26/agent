"""Brain event helpers for AION."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from ..core.event_bus import Event
from .models import BrainRequest, BrainResponse, ContextSnapshot, IntentResult, BrainDecision


class BrainEventNames:
    """Canonical brain event names."""

    REQUEST_RECEIVED = "BrainRequestReceived"
    INTENT_ANALYZED = "BrainIntentAnalyzed"
    CONTEXT_BUILT = "BrainContextBuilt"
    MEMORY_RETRIEVED = "BrainMemoryRetrieved"
    PLAN_CREATED = "BrainPlanCreated"
    REASONED = "BrainReasoned"
    TASK_SELECTED = "BrainTaskSelected"
    RESPONSE_GENERATED = "BrainResponseGenerated"
    MEMORY_UPDATED = "BrainMemoryUpdated"
    ERROR = "BrainError"


def build_event(name: str, payload: Any, *, source: str = "brain") -> Event:
    return Event(name=name, payload=_to_payload(payload), source=source)


def request_received(request: BrainRequest) -> Event:
    return build_event(BrainEventNames.REQUEST_RECEIVED, request)


def intent_analyzed(intent: IntentResult) -> Event:
    return build_event(BrainEventNames.INTENT_ANALYZED, intent)


def context_built(context: ContextSnapshot) -> Event:
    return build_event(BrainEventNames.CONTEXT_BUILT, context)


def memory_retrieved(payload: dict[str, Any]) -> Event:
    return build_event(BrainEventNames.MEMORY_RETRIEVED, payload)


def plan_created(plan: Any) -> Event:
    return build_event(BrainEventNames.PLAN_CREATED, plan)


def reasoned(decision: BrainDecision) -> Event:
    return build_event(BrainEventNames.REASONED, decision)


def task_selected(decision: BrainDecision) -> Event:
    return build_event(BrainEventNames.TASK_SELECTED, decision)


def response_generated(response: BrainResponse) -> Event:
    return build_event(BrainEventNames.RESPONSE_GENERATED, response)


def memory_updated(payload: dict[str, Any]) -> Event:
    return build_event(BrainEventNames.MEMORY_UPDATED, payload)


def brain_error(error: Exception) -> Event:
    return build_event(
        BrainEventNames.ERROR,
        {"type": error.__class__.__name__, "message": str(error)},
    )


def _to_payload(payload: Any) -> dict[str, Any]:
    if is_dataclass(payload):
        return asdict(payload)
    if isinstance(payload, dict):
        return dict(payload)
    return {"value": payload}
