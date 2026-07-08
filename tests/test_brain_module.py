"""Tests for the AION cognitive brain."""

from __future__ import annotations

import asyncio
from pathlib import Path

from aion.brain import BrainEventNames, BrainRequest, BrainService, BrainSource
from aion.brain.llm import LLMMessage, LLMResponse, LLMUsage
from aion.config.settings import RuntimeSettings
from aion.core.event_bus import EventBus
from aion.memory.store import JsonMemoryStore
from aion.planner.planner import RuleBasedPlanner


class MockLLMProvider:
    """Deterministic provider used to validate the brain abstraction."""

    def __init__(self) -> None:
        self.calls: list[list[LLMMessage]] = []

    async def complete(self, messages, *, temperature: float = 0.2, timeout_seconds: float = 30.0) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(text="Create the app, install dependencies, and verify the result.", usage=LLMUsage(prompt_tokens=18, completion_tokens=10))

    async def stream(self, messages, *, temperature: float = 0.2, timeout_seconds: float = 30.0):
        response = await self.complete(messages, temperature=temperature, timeout_seconds=timeout_seconds)
        for token in response.text.split():
            yield token


def test_brain_service_runs_pipeline_and_updates_memory(tmp_path: Path) -> None:
    """The brain should analyze intent, reason, plan, publish events, and persist state."""

    async def scenario() -> tuple[list[str], object, list[str]]:
        bus = EventBus()
        memory_store = JsonMemoryStore(tmp_path / "memory.json")
        provider = MockLLMProvider()
        observed: list[str] = []

        def capture(event) -> None:
            observed.append(event.name)

        bus.subscribe(capture)
        service = BrainService(
            settings=RuntimeSettings(),
            event_bus=bus,
            planner=RuleBasedPlanner(),
            memory_store=memory_store,
            llm_provider=provider,
        )

        response = await service.process_request(
            BrainRequest(text="Build a React app", source=BrainSource.CODING, conversation_id="conv-1")
        )
        await bus.drain()
        await bus.shutdown()
        return observed, response, [entry.key for entry in memory_store.list()]

    observed, response, keys = asyncio.run(scenario())

    assert response.intent.intent == "coding_request"
    assert response.decision.selected_agent.agent == "coding"
    assert response.plan.goal == "Build a React app"
    assert response.decision.response_text.startswith("Create the app")
    assert BrainEventNames.REQUEST_RECEIVED in observed
    assert BrainEventNames.INTENT_ANALYZED in observed
    assert BrainEventNames.PLAN_CREATED in observed
    assert BrainEventNames.RESPONSE_GENERATED in observed
    assert "brain.conversation" in keys
    assert "brain.task.completed" in keys
