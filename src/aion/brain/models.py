"""Brain domain models for AION."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from ..planner.planner import Plan


class BrainSource(str, Enum):
    """Origin of a brain request."""

    VOICE = "voice"
    VISION = "vision"
    GESTURE = "gesture"
    BROWSER = "browser"
    CODING = "coding"
    AUTOMATION = "automation"
    FILE_MANAGER = "file_manager"
    DESKTOP_CONTROLLER = "desktop_controller"
    SYSTEM = "system"


class BrainPriority(int, Enum):
    """Brain request priority."""

    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass(frozen=True, slots=True)
class BrainRequest:
    """Normalized input flowing through the brain pipeline."""

    text: str
    source: BrainSource
    conversation_id: str
    request_id: UUID = field(default_factory=uuid4)
    priority: BrainPriority = BrainPriority.NORMAL
    metadata: dict[str, Any] = field(default_factory=dict)
    response_hint: str | None = None
    allow_long_running: bool = False
    can_interrupt: bool = True


@dataclass(frozen=True, slots=True)
class IntentResult:
    """Intent analysis output."""

    intent: str
    confidence: float
    agent: str
    required_capabilities: tuple[str, ...] = field(default_factory=tuple)
    is_actionable: bool = True


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """Relevant memory retrieved for the request context."""

    key: str
    value: str
    score: float


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """Built runtime context for a request."""

    request: BrainRequest
    intent: IntentResult
    recent_messages: tuple[str, ...] = field(default_factory=tuple)
    preferences: tuple[str, ...] = field(default_factory=tuple)
    past_tasks: tuple[str, ...] = field(default_factory=tuple)
    failures: tuple[str, ...] = field(default_factory=tuple)
    project_state: tuple[str, ...] = field(default_factory=tuple)
    memory_hits: tuple[MemoryHit, ...] = field(default_factory=tuple)
    summary: str = ""


@dataclass(frozen=True, slots=True)
class BrainReasoningTrace:
    """Deterministic reasoning metadata for observability and debugging."""

    steps: tuple[str, ...] = field(default_factory=tuple)
    reflection: str = ""
    verification: str = ""


@dataclass(frozen=True, slots=True)
class BrainAgentSelection:
    """Chosen downstream agent or subsystem."""

    agent: str
    reason: str


@dataclass(frozen=True, slots=True)
class BrainTask:
    """Executable unit emitted by the planner pipeline."""

    description: str
    order: int
    agent: str
    retryable: bool = True


@dataclass(frozen=True, slots=True)
class BrainDecision:
    """Brain decision output after reasoning and planning."""

    selected_agent: BrainAgentSelection
    tasks: tuple[BrainTask, ...]
    response_text: str
    confidence: float
    can_resume: bool = True


@dataclass(frozen=True, slots=True)
class BrainResponse:
    """Final response returned by the brain pipeline."""

    request_id: UUID
    conversation_id: str
    intent: IntentResult
    context: ContextSnapshot
    plan: Plan
    decision: BrainDecision
    reasoning: BrainReasoningTrace
    token_usage: int = 0
    streamed: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True, slots=True)
class BrainStateEntry:
    """Snapshot of conversation state."""

    conversation_id: str
    request_id: UUID
    text: str
    response_text: str
    intent: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
