"""Conversational tests for the AION Brain module."""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

from aion.config.settings import RuntimeSettings
from aion.core.event_bus import EventBus
from aion.planner.planner import RuleBasedPlanner
from aion.brain import BrainRequest, BrainService, BrainSource


def test_brain_greeting_handling() -> None:
    """The brain should handle greetings conversationally without creating plan tasks."""
    async def run():
        bus = EventBus()
        settings = RuntimeSettings()
        planner = RuleBasedPlanner()
        
        service = BrainService(
            settings=settings,
            event_bus=bus,
            planner=planner,
            memory_store=None,
        )

        request = BrainRequest(
            text="Hello there!",
            source=BrainSource.SYSTEM,
            conversation_id="test_conversation_1",
        )
        
        response = await service.process_request(request)
        await bus.shutdown()
        return response

    response = asyncio.run(run())
    assert "Hello! I am AION" in response.decision.response_text
    assert len(response.decision.tasks) == 0
    assert response.decision.selected_agent.agent == "brain"


def test_brain_small_talk_handling() -> None:
    """The brain should handle small talk conversationally without creating plan tasks."""
    async def run():
        bus = EventBus()
        settings = RuntimeSettings()
        planner = RuleBasedPlanner()
        
        service = BrainService(
            settings=settings,
            event_bus=bus,
            planner=planner,
            memory_store=None,
        )

        request = BrainRequest(
            text="who are you?",
            source=BrainSource.SYSTEM,
            conversation_id="test_conversation_2",
        )
        
        response = await service.process_request(request)
        await bus.shutdown()
        return response

    response = asyncio.run(run())
    assert "I am AION" in response.decision.response_text
    assert len(response.decision.tasks) == 0
    assert response.decision.selected_agent.agent == "brain"


def test_brain_intent_clarification() -> None:
    """The brain should request clarification for ambiguous inputs."""
    async def run():
        bus = EventBus()
        settings = RuntimeSettings()
        planner = RuleBasedPlanner()
        
        service = BrainService(
            settings=settings,
            event_bus=bus,
            planner=planner,
            memory_store=None,
        )

        # Singular verb "open" is ambiguous
        request = BrainRequest(
            text="open",
            source=BrainSource.SYSTEM,
            conversation_id="test_conversation_3",
        )
        
        response = await service.process_request(request)
        await bus.shutdown()
        return response

    response = asyncio.run(run())
    assert "Which application or task would you like me to launch?" in response.decision.response_text
    assert len(response.decision.tasks) == 0
    assert response.decision.selected_agent.agent == "brain"


def test_brain_debug_mode_visibility() -> None:
    """The brain should hide internal planner details unless debug mode is enabled."""
    async def run():
        bus = EventBus()
        settings = RuntimeSettings()
        planner = RuleBasedPlanner()
        
        service = BrainService(
            settings=settings,
            event_bus=bus,
            planner=planner,
            memory_store=None,
        )

        request = BrainRequest(
            text="write code to sort numbers",
            source=BrainSource.SYSTEM,
            conversation_id="test_conversation_4",
        )

        # 1. Normal mode (Debug False)
        if "AION_DEBUG" in os.environ:
            del os.environ["AION_DEBUG"]
            
        response_normal = await service.process_request(request)

        # 2. Debug mode (Debug True)
        os.environ["AION_DEBUG"] = "true"
        response_debug = await service.process_request(request)
        
        # Cleanup
        del os.environ["AION_DEBUG"]
        await bus.shutdown()
        return response_normal, response_debug

    response_normal, response_debug = asyncio.run(run())
    assert "[DEBUG - Intent:" not in response_normal.decision.response_text
    assert "I have processed your request for writing code" in response_normal.decision.response_text
    assert "[DEBUG - Intent: coding_request, Agent: coding" in response_debug.decision.response_text
