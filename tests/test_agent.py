"""Comprehensive unit, integration, lifecycle, recovery, session, and event bus tests for the Agent Framework."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import uuid4

import pytest

from aion.agent.base import AgentContext, AgentDescriptor, AgentState, BaseAgent, AgentSession
from aion.agent.manager import AgentManager
from aion.agent.module import build_agent_module
from aion.agent.registry import AgentRegistry
from aion.config.settings import RuntimeSettings
from aion.core.event_bus import Event, EventBus


class StubAgent(BaseAgent):
    """Stub agent implementation to test lifecycle, hook, and execution pipelines."""

    def __init__(self, descriptor: AgentDescriptor, event_bus: EventBus | None = None) -> None:
        super().__init__(descriptor, event_bus=event_bus)
        self.initialize_called = False
        self.prepare_called = False
        self.execute_called = False
        self.pause_called = False
        self.resume_called = False
        self.cancel_called = False
        self.cleanup_called = False
        self.fail_on_execute = False
        self.health_ok = True

    async def _on_initialize(self) -> None:
        self.initialize_called = True

    async def _on_prepare(self) -> None:
        self.prepare_called = True

    async def _on_execute(self) -> Any:
        self.execute_called = True
        if self.fail_on_execute:
            raise ValueError("Simulated execution failure")
        return "stub_success"

    async def _on_pause(self) -> None:
        self.pause_called = True

    async def _on_resume(self) -> None:
        self.resume_called = True

    async def _on_cancel(self) -> None:
        self.cancel_called = True

    async def _on_cleanup(self) -> None:
        self.cleanup_called = True

    async def _on_health_check(self) -> tuple[bool, str]:
        return self.health_ok, "healthy" if self.health_ok else "unhealthy"


@pytest.fixture
def event_bus() -> EventBus:
    return EventBus()


@pytest.fixture
def registry() -> AgentRegistry:
    return AgentRegistry()


@pytest.fixture
def manager(registry: AgentRegistry, event_bus: EventBus) -> AgentManager:
    return AgentManager(registry=registry, event_bus=event_bus)


@pytest.fixture
def agent_desc() -> AgentDescriptor:
    return AgentDescriptor(
        id="stub_agent",
        name="Stub Agent",
        capabilities=frozenset({"testing", "stub_work"}),
        priority=200,
        dependencies=[],
        permissions=frozenset({"test_permission"}),
        supported_platforms=["win32", "linux", "darwin"],
    )


# ---------------------------------------------------------------------------
# 1. Base Agent State Machine & Lifecycle Tests
# ---------------------------------------------------------------------------
def test_agent_state_machine(agent_desc: AgentDescriptor) -> None:
    async def run_test():
        agent = StubAgent(agent_desc)
        assert agent.state == AgentState.UNINITIALIZED

        ctx = AgentContext(user_request="run stub")

        # 1. Initialize
        await agent.initialize(ctx)
        assert agent.state == AgentState.READY
        assert agent.initialize_called

        # 2. Prepare
        await agent.prepare()
        assert agent.prepare_called

        # 3. Execute
        res = await agent.execute(ctx)
        assert res == "stub_success"
        assert agent.state == AgentState.COMPLETED
        assert agent.execute_called

        # 4. Cleanup
        await agent.cleanup()
        assert agent.state == AgentState.UNINITIALIZED
        assert agent.cleanup_called

    asyncio.run(run_test())


def test_agent_state_invalid_transitions(agent_desc: AgentDescriptor) -> None:
    async def run_test():
        agent = StubAgent(agent_desc)

        # Cannot prepare before initialization
        with pytest.raises(RuntimeError):
            await agent.prepare()

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 2. Agent Registry Tests
# ---------------------------------------------------------------------------
def test_agent_registry(registry: AgentRegistry, agent_desc: AgentDescriptor) -> None:
    agent = StubAgent(agent_desc)
    registry.register(agent)

    # Prevent duplicates
    with pytest.raises(ValueError):
        registry.register(agent)

    assert registry.get("stub_agent") == agent
    assert len(registry.list_agents()) == 1

    matches = registry.find_by_capability("testing")
    assert len(matches) == 1
    assert matches[0] == agent

    registry.unregister("stub_agent")
    assert registry.get("stub_agent") is None


# ---------------------------------------------------------------------------
# 3. Agent Manager Selection & Dynamic Routing Tests
# ---------------------------------------------------------------------------
def test_agent_manager_selection(manager: AgentManager, registry: AgentRegistry) -> None:
    desc_low = AgentDescriptor(
        id="low_priority",
        name="Low Priority Agent",
        capabilities=frozenset({"stub_work"}),
        priority=50,
        supported_platforms=["win32", "linux", "darwin"],
    )
    desc_high = AgentDescriptor(
        id="high_priority",
        name="High Priority Agent",
        capabilities=frozenset({"stub_work"}),
        priority=500,
        supported_platforms=["win32", "linux", "darwin"],
    )

    agent_low = StubAgent(desc_low)
    agent_high = StubAgent(desc_high)

    registry.register(agent_low)
    registry.register(agent_high)

    # 1. Capability match & Sorting by Priority
    selected = manager.select_agent("stub_work")
    assert selected is not None
    assert selected.descriptor.id == "high_priority"

    # 2. Platform mismatch filtering
    desc_platform = AgentDescriptor(
        id="platform_agent",
        name="Platform Agent",
        capabilities=frozenset({"stub_work"}),
        priority=1000,
        supported_platforms=["unsupported_os"],
    )
    registry.register(StubAgent(desc_platform))
    selected2 = manager.select_agent("stub_work", platform="win32")
    assert selected2.descriptor.id == "high_priority"  # platform_agent ignored


# ---------------------------------------------------------------------------
# 4. Agent Manager Execution & Telemetry Tests
# ---------------------------------------------------------------------------
def test_agent_manager_execution_telemetry(manager: AgentManager, registry: AgentRegistry, agent_desc: AgentDescriptor) -> None:
    async def run_test():
        agent = StubAgent(agent_desc)
        registry.register(agent)

        ctx = AgentContext(user_request="run manager test")
        res = await manager.execute_agent("stub_agent", ctx)
        assert res == "stub_success"

        # Check telemetry
        sessions = manager.get_all_sessions()
        assert len(sessions) == 1
        sess = sessions[0]
        assert sess.agent_id == "stub_agent"
        assert sess.state == AgentState.UNINITIALIZED  # cleanup called which returns state to UNINITIALIZED

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 5. Retry and Recovery Tests
# ---------------------------------------------------------------------------
def test_agent_retry_and_recovery(manager: AgentManager, registry: AgentRegistry, agent_desc: AgentDescriptor) -> None:
    async def run_test():
        agent = StubAgent(agent_desc)
        agent.fail_on_execute = True
        registry.register(agent)

        ctx = AgentContext(user_request="trigger retries")

        # Expect runtime error after retries exhausted
        with pytest.raises(RuntimeError):
            await manager.execute_agent("stub_agent", ctx, max_retries=2)

        sessions = manager.get_all_sessions()
        assert len(sessions) == 1
        assert sessions[0].retries == 2
        assert sessions[0].failures == 3  # Initial failure + 2 retries

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 6. Session Tree Tracking Tests
# ---------------------------------------------------------------------------
def test_agent_session_tree(manager: AgentManager, registry: AgentRegistry) -> None:
    async def run_test():
        desc_parent = AgentDescriptor(
            id="parent_agent",
            name="Parent Agent",
            capabilities=frozenset({"parent"}),
        )
        desc_child = AgentDescriptor(
            id="child_agent",
            name="Child Agent",
            capabilities=frozenset({"child"}),
        )

        registry.register(StubAgent(desc_parent))
        registry.register(StubAgent(desc_child))

        parent_sess_id = uuid4()
        parent_sess = AgentSession(session_id=parent_sess_id, agent_id="parent_agent")
        manager._active_sessions[parent_sess_id] = parent_sess

        ctx = AgentContext(user_request="nested run")
        await manager.execute_agent("child_agent", ctx, parent_session_id=parent_sess_id)

        # Child session registered under parent's tree
        assert len(parent_sess.child_session_ids) == 1
        child_id = parent_sess.child_session_ids[0]
        child_sess = manager.get_session(child_id)
        assert child_sess is not None
        assert child_sess.parent_session_id == parent_sess_id

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 7. Event Bus Communication Tests
# ---------------------------------------------------------------------------
def test_agent_event_bus(manager: AgentManager, registry: AgentRegistry, agent_desc: AgentDescriptor, event_bus: EventBus) -> None:
    async def run_test():
        events = []

        async def on_event(event: Event) -> None:
            events.append(event)

        event_bus.subscribe(on_event, event_name="AgentStateChanged")
        event_bus.subscribe(on_event, event_name="AgentExecutionStarted")
        event_bus.subscribe(on_event, event_name="AgentExecutionFinished")
        await event_bus.start()

        agent = StubAgent(agent_desc, event_bus=event_bus)
        registry.register(agent)

        ctx = AgentContext(user_request="trigger events")
        await manager.execute_agent("stub_agent", ctx)

        await asyncio.sleep(0.05)
        event_names = [e.name for e in events]
        assert "AgentStateChanged" in event_names
        assert "AgentExecutionStarted" in event_names
        assert "AgentExecutionFinished" in event_names

        await event_bus.shutdown()

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 8. Agent Framework Module Lifecycle Tests
# ---------------------------------------------------------------------------
def test_agent_module_lifecycle() -> None:
    async def run_test():
        settings = RuntimeSettings()
        event_bus = EventBus()

        module = build_agent_module(
            settings=settings,
            event_bus=event_bus,
        )

        assert module.status() == "stopped"
        module.start()
        assert module.status() == "running"

        agent_desc = AgentDescriptor(id="module_agent", name="Module Agent", capabilities=frozenset({"test"}))
        module.registry.register(StubAgent(agent_desc))
        assert len(module.registry.list_agents()) == 1

        module.stop()
        assert module.status() == "stopped"
        assert len(module.registry.list_agents()) == 0  # cleared on stop

    asyncio.run(run_test())
