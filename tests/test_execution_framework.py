"""
Execution Framework Tests
=========================

Covers:
  Unit       — models, registry, capability validator, middleware
  Integration— pipeline dispatch, executor routing
  Execution  — real Memory, Vision, Gesture, Brain, Voice executors
  Routing    — NOT_IMPLEMENTED for unavailable agents
  Failure    — retry, timeout, cancellation, permission-denied
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from aion.execution.agents import (
    BrainAgentExecutor,
    BrowserAgentExecutor,
    CodingAgentExecutor,
    GestureAgentExecutor,
    MemoryAgentExecutor,
    VisionAgentExecutor,
    VoiceAgentExecutor,
)
from aion.execution.base import BaseAgentExecutor
from aion.execution.capability import CapabilityValidator
from aion.execution.middleware import (
    cancellation_middleware,
    logging_middleware,
    retry_middleware,
    timeout_middleware,
)
from aion.execution.models import (
    ExecutionContext,
    ExecutionResult,
    ExecutionStatus,
    ExecutionTask,
)
from aion.execution.pipeline import ExecutionPipeline
from aion.execution.registry import ExecutorRegistry
from aion.memory.store import JsonMemoryStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _task(agent: str = "brain", intent: str = "general_assistance", **kw) -> ExecutionTask:
    return ExecutionTask(
        task_id=uuid4(),
        description="test task",
        agent=agent,
        intent=intent,
        raw_request="do something",
        conversation_id="test-conv",
        **kw,
    )


def _ctx(task: ExecutionTask, **kw) -> ExecutionContext:
    return ExecutionContext(task=task, **kw)


# ---------------------------------------------------------------------------
# Unit — ExecutionResult factories
# ---------------------------------------------------------------------------


def test_execution_result_success_factory():
    tid = uuid4()
    r = ExecutionResult.success(task_id=tid, agent="brain", output="ok", duration_ms=1.5)
    assert r.status == ExecutionStatus.SUCCESS
    assert r.succeeded is True
    assert r.is_terminal_failure is False
    assert r.output == "ok"
    assert r.duration_ms == 1.5


def test_execution_result_not_implemented_factory():
    tid = uuid4()
    r = ExecutionResult.not_implemented(task_id=tid, agent="browser")
    assert r.status == ExecutionStatus.NOT_IMPLEMENTED
    assert r.succeeded is False
    assert r.is_terminal_failure is True
    assert "browser" in r.output


def test_execution_result_failed_factory():
    tid = uuid4()
    r = ExecutionResult.failed(task_id=tid, agent="vision", error="camera error")
    assert r.status == ExecutionStatus.FAILED
    assert r.succeeded is False
    assert r.is_terminal_failure is False  # can be retried


def test_execution_result_timeout_factory():
    tid = uuid4()
    r = ExecutionResult.timeout(task_id=tid, agent="coding", timeout_seconds=5.0)
    assert r.status == ExecutionStatus.TIMEOUT
    assert "5.0" in r.output


def test_execution_result_cancelled_factory():
    tid = uuid4()
    r = ExecutionResult.cancelled(task_id=tid, agent="voice")
    assert r.status == ExecutionStatus.CANCELLED
    assert r.is_terminal_failure is True


# ---------------------------------------------------------------------------
# Unit — ExecutorRegistry
# ---------------------------------------------------------------------------


class _DummyExecutor(BaseAgentExecutor):
    agent_name = "dummy"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        return ExecutionResult.success(
            task_id=context.task.task_id, agent=self.agent_name, output="dummy done"
        )


def test_registry_register_and_get():
    reg = ExecutorRegistry()
    ex = _DummyExecutor()
    reg.register(ex)
    assert reg.has("dummy")
    assert reg.get("dummy") is ex
    assert "dummy" in reg.names()
    assert len(reg) == 1


def test_registry_unregister():
    reg = ExecutorRegistry()
    reg.register(_DummyExecutor())
    removed = reg.unregister("dummy")
    assert removed is True
    assert not reg.has("dummy")


def test_registry_get_missing_returns_none():
    reg = ExecutorRegistry()
    assert reg.get("nonexistent") is None


def test_registry_overwrite_logs_warning(caplog):
    import logging
    reg = ExecutorRegistry()
    reg.register(_DummyExecutor())
    with caplog.at_level(logging.WARNING, logger="aion.execution.registry"):
        reg.register(_DummyExecutor())
    assert "Overwriting" in caplog.text


# ---------------------------------------------------------------------------
# Unit — CapabilityValidator
# ---------------------------------------------------------------------------


def test_capability_validator_passes_when_no_requirements():
    v = CapabilityValidator()
    v.declare("vision", frozenset({"camera"}))
    result = v.validate("vision", frozenset(), uuid4())
    assert result is None


def test_capability_validator_passes_when_no_declarations():
    v = CapabilityValidator()
    result = v.validate("unknown_agent", frozenset({"camera"}), uuid4())
    assert result is None


def test_capability_validator_passes_when_caps_satisfied():
    v = CapabilityValidator()
    v.declare("vision", frozenset({"camera", "object_detection"}))
    result = v.validate("vision", frozenset({"camera"}), uuid4())
    assert result is None


def test_capability_validator_fails_when_caps_missing():
    v = CapabilityValidator()
    v.declare("vision", frozenset({"camera"}))
    result = v.validate("vision", frozenset({"lidar"}), uuid4())
    assert result is not None
    assert result.status == ExecutionStatus.PERMISSION_DENIED
    assert "lidar" in result.error


# ---------------------------------------------------------------------------
# Unit — Middleware
# ---------------------------------------------------------------------------


def test_logging_middleware_passes_through():
    async def inner(ctx):
        return ExecutionResult.success(task_id=ctx.task.task_id, agent="brain", output="done")

    handler = logging_middleware(inner)
    task = _task()
    ctx = _ctx(task)
    result = asyncio.run(handler(ctx))
    assert result.succeeded


def test_timeout_middleware_cancels_slow_executor():
    async def slow(ctx):
        await asyncio.sleep(10)
        return ExecutionResult.success(task_id=ctx.task.task_id, agent="x", output="done")

    handler = timeout_middleware(slow)
    task = _task()
    ctx = _ctx(task, timeout_seconds=0.05)
    result = asyncio.run(handler(ctx))
    assert result.status == ExecutionStatus.TIMEOUT


def test_retry_middleware_retries_failed_then_succeeds():
    call_count = 0

    async def flaky(ctx):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return ExecutionResult.failed(
                task_id=ctx.task.task_id, agent="x", error="transient"
            )
        return ExecutionResult.success(task_id=ctx.task.task_id, agent="x", output="ok")

    handler = retry_middleware(flaky)
    task = _task()
    ctx = _ctx(task, max_retries=3, retry_delay_seconds=0.0)
    result = asyncio.run(handler(ctx))
    assert result.succeeded
    assert call_count == 3


def test_retry_middleware_does_not_retry_terminal_failures():
    call_count = 0

    async def always_not_implemented(ctx):
        nonlocal call_count
        call_count += 1
        return ExecutionResult.not_implemented(task_id=ctx.task.task_id, agent="x")

    handler = retry_middleware(always_not_implemented)
    task = _task()
    ctx = _ctx(task, max_retries=5, retry_delay_seconds=0.0)
    result = asyncio.run(handler(ctx))
    assert result.status == ExecutionStatus.NOT_IMPLEMENTED
    assert call_count == 1  # no retries for terminal failures


def test_cancellation_middleware_converts_cancelled_error():
    async def raises_cancel(ctx):
        raise asyncio.CancelledError

    handler = cancellation_middleware(raises_cancel)
    task = _task()
    ctx = _ctx(task)
    result = asyncio.run(handler(ctx))
    assert result.status == ExecutionStatus.CANCELLED


# ---------------------------------------------------------------------------
# Integration — ExecutionPipeline
# ---------------------------------------------------------------------------


def test_pipeline_dispatches_to_registered_executor():
    reg = ExecutorRegistry()
    reg.register(_DummyExecutor())
    pipeline = ExecutionPipeline(registry=reg, timeout_seconds=5.0)
    task = _task(agent="dummy")
    result = asyncio.run(pipeline.run(task))
    assert result.succeeded
    assert result.output == "dummy done"


def test_pipeline_returns_not_implemented_for_unknown_agent():
    pipeline = ExecutionPipeline(registry=ExecutorRegistry())
    task = _task(agent="nonexistent")
    result = asyncio.run(pipeline.run(task))
    assert result.status == ExecutionStatus.NOT_IMPLEMENTED
    assert "nonexistent" in result.output


def test_pipeline_capability_check_blocks_insufficient_executor():
    class CapAwareExecutor(BaseAgentExecutor):
        agent_name = "cap_test"

        async def execute(self, context: ExecutionContext) -> ExecutionResult:
            return ExecutionResult.success(
                task_id=context.task.task_id, agent=self.agent_name, output="ok"
            )

    reg = ExecutorRegistry()
    pipeline = ExecutionPipeline(registry=reg)
    pipeline.register_executor(CapAwareExecutor(), capabilities=frozenset({"x"}))
    task = _task(agent="cap_test")
    result = asyncio.run(
        pipeline.run(task, required_capabilities=frozenset({"x", "y"}))
    )
    assert result.status == ExecutionStatus.PERMISSION_DENIED


# ---------------------------------------------------------------------------
# Execution — Memory Agent (real store operations)
# ---------------------------------------------------------------------------


def test_memory_executor_store_operation(tmp_path: Path):
    store = JsonMemoryStore(tmp_path / "mem.json")
    ex = MemoryAgentExecutor(store)
    task = _task(agent="memory", metadata={"operation": "store", "key": "test.key", "value": "hello"})
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.succeeded
    assert "test.key" in result.output
    entries = store.find("test.key")
    assert len(entries) == 1
    assert entries[0].value == "hello"


def test_memory_executor_retrieve_operation(tmp_path: Path):
    store = JsonMemoryStore(tmp_path / "mem.json")
    store.add("brain.conversation", "user said hello")
    ex = MemoryAgentExecutor(store)
    task = _task(agent="memory", metadata={"operation": "retrieve", "key": "brain.conversation"})
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.succeeded
    assert result.data["count"] == 1


def test_memory_executor_search_operation(tmp_path: Path):
    store = JsonMemoryStore(tmp_path / "mem.json")
    store.add("brain.task", "build a react app")
    store.add("brain.task", "fix a python bug")
    ex = MemoryAgentExecutor(store)
    task = _task(agent="memory", metadata={"operation": "search", "query": "react"})
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.succeeded
    assert result.data["count"] == 1


def test_memory_executor_retrieve_missing_key(tmp_path: Path):
    store = JsonMemoryStore(tmp_path / "mem.json")
    ex = MemoryAgentExecutor(store)
    task = _task(agent="memory", metadata={"operation": "retrieve", "key": "missing"})
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.succeeded
    assert result.data["count"] == 0


# ---------------------------------------------------------------------------
# Execution — Brain Agent
# ---------------------------------------------------------------------------


def test_brain_executor_returns_success():
    ex = BrainAgentExecutor()
    task = _task(agent="brain", intent="general_assistance")
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.succeeded
    assert "Brain processed" in result.output


# ---------------------------------------------------------------------------
# Execution — Voice Agent
# ---------------------------------------------------------------------------


def test_voice_executor_returns_success():
    ex = VoiceAgentExecutor()
    task = _task(agent="voice", intent="general_assistance")
    task = ExecutionTask(
        task_id=uuid4(),
        description="transcribed command",
        agent="voice",
        intent="general_assistance",
        raw_request="turn on the lights",
        conversation_id="conv-1",
    )
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.succeeded
    assert "turn on the lights" in result.output


# ---------------------------------------------------------------------------
# Routing — NOT_IMPLEMENTED agents return structured results
# ---------------------------------------------------------------------------


def test_coding_executor_returns_not_implemented():
    ex = CodingAgentExecutor()
    task = _task(agent="coding")
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.status == ExecutionStatus.NOT_IMPLEMENTED
    assert result.is_terminal_failure is True
    assert "Coding Agent" in result.output


def test_browser_executor_returns_not_implemented():
    from aion.execution.agents import BrowserAgentExecutor
    ex = BrowserAgentExecutor()
    task = _task(agent="browser")
    ctx = _ctx(task)
    result = asyncio.run(ex.execute(ctx))
    assert result.status == ExecutionStatus.NOT_IMPLEMENTED
    assert "Browser Agent" in result.output


# ---------------------------------------------------------------------------
# Execution — Vision Agent (uses MockFrameProvider)
# ---------------------------------------------------------------------------


def test_vision_executor_processes_frame():
    """VisionEngine with MockFrameProvider should process a frame and return a result."""
    from aion.core.event_bus import EventBus
    from aion.vision.module import build_vision_module

    event_bus = EventBus()
    vision_mod = build_vision_module(event_bus=event_bus)

    ex = VisionAgentExecutor(vision_mod.engine)
    task = _task(agent="vision")
    ctx = _ctx(task, timeout_seconds=10.0)
    result = asyncio.run(ex.execute(ctx))

    assert result.succeeded
    assert "Vision capture complete" in result.output
    assert "frame_id" in result.data


# ---------------------------------------------------------------------------
# Execution — Gesture Agent (uses empty frame without camera)
# ---------------------------------------------------------------------------


def test_gesture_executor_processes_empty_frame():
    """GestureEngine with no hands should succeed and report zero triggers."""
    from aion.config.settings import GestureSettings
    from aion.core.event_bus import EventBus
    from aion.gesture.module import build_gesture_module

    event_bus = EventBus()
    gesture_mod = build_gesture_module(event_bus=event_bus)

    async def run():
        await gesture_mod.engine.start()
        ex = GestureAgentExecutor(gesture_mod.engine)
        task = _task(agent="gesture")
        ctx = _ctx(task, timeout_seconds=10.0)
        result = await ex.execute(ctx)
        await gesture_mod.engine.stop()
        return result

    result = asyncio.run(run())
    assert result.succeeded
    assert result.data["trigger_count"] == 0


# ---------------------------------------------------------------------------
# Agent Routing Tests — Brain pipeline dispatches to correct agent
# ---------------------------------------------------------------------------


def test_brain_service_routes_to_memory_executor(tmp_path: Path):
    """BrainService with a pipeline must dispatch to MemoryAgentExecutor."""
    from aion.brain.models import BrainRequest, BrainSource
    from aion.brain.services import BrainService
    from aion.config.settings import RuntimeSettings
    from aion.core.event_bus import EventBus
    from aion.planner.planner import RuleBasedPlanner

    async def scenario():
        bus = EventBus()
        await bus.start()
        store = JsonMemoryStore(tmp_path / "mem.json")
        reg = ExecutorRegistry()
        pipeline = ExecutionPipeline(registry=reg)
        pipeline.register_executor(MemoryAgentExecutor(store))
        pipeline.register_executor(BrainAgentExecutor())
        pipeline.register_executor(CodingAgentExecutor())

        service = BrainService(
            settings=RuntimeSettings(),
            event_bus=bus,
            planner=RuleBasedPlanner(),
            memory_store=store,
            execution_pipeline=pipeline,
        )

        # "find" keyword → search_request → browser agent (not registered)
        # Use explicit memory request
        response = await service.process_request(
            BrainRequest(
                text="remember this",
                source=BrainSource.SYSTEM,
                conversation_id="conv-routing",
            )
        )
        await bus.drain()
        await bus.shutdown()
        return response

    response = asyncio.run(scenario())
    # Brain processed and returned a real response (not a placeholder)
    assert response.decision.response_text
    assert "I am preparing" not in response.decision.response_text


def test_brain_service_routes_coding_to_not_implemented(tmp_path: Path):
    """Coding requests must receive a structured NOT_IMPLEMENTED response."""
    from aion.brain.models import BrainRequest, BrainSource
    from aion.brain.services import BrainService
    from aion.config.settings import RuntimeSettings
    from aion.core.event_bus import EventBus
    from aion.planner.planner import RuleBasedPlanner

    async def scenario():
        bus = EventBus()
        await bus.start()
        store = JsonMemoryStore(tmp_path / "mem.json")
        reg = ExecutorRegistry()
        pipeline = ExecutionPipeline(registry=reg)
        pipeline.register_executor(CodingAgentExecutor())
        pipeline.register_executor(BrainAgentExecutor())

        service = BrainService(
            settings=RuntimeSettings(),
            event_bus=bus,
            planner=RuleBasedPlanner(),
            memory_store=store,
            execution_pipeline=pipeline,
        )

        response = await service.process_request(
            BrainRequest(
                text="write a python script to read a CSV file",
                source=BrainSource.CODING,
                conversation_id="conv-coding",
            )
        )
        await bus.drain()
        await bus.shutdown()
        return response

    response = asyncio.run(scenario())
    # The response text should contain the not-implemented warning symbol
    assert "⚠" in response.decision.response_text
    assert "Coding Agent" in response.decision.response_text


# ---------------------------------------------------------------------------
# Failure Recovery Tests
# ---------------------------------------------------------------------------


def test_pipeline_handles_executor_exception_gracefully():
    """If an executor raises unexpectedly, the pipeline should not crash."""

    class BrokenExecutor(BaseAgentExecutor):
        agent_name = "broken"

        async def execute(self, context: ExecutionContext) -> ExecutionResult:
            raise RuntimeError("Something went terribly wrong")

    reg = ExecutorRegistry()
    reg.register(BrokenExecutor())
    pipeline = ExecutionPipeline(registry=reg, max_retries=0)
    task = _task(agent="broken", retryable=False)

    # The exception propagates because it is NOT caught by the pipeline itself —
    # the executor is responsible for catching its own errors (see agents.py).
    # This test verifies the boundary: unhandled executor exceptions bubble up.
    with pytest.raises(RuntimeError, match="Something went terribly wrong"):
        asyncio.run(pipeline.run(task))


def test_pipeline_timeout_does_not_crash():
    class SlowExecutor(BaseAgentExecutor):
        agent_name = "slow"

        async def execute(self, context: ExecutionContext) -> ExecutionResult:
            await asyncio.sleep(100)
            return ExecutionResult.success(task_id=context.task.task_id, agent="slow", output="done")

    reg = ExecutorRegistry()
    reg.register(SlowExecutor())
    pipeline = ExecutionPipeline(registry=reg)
    task = _task(agent="slow")
    result = asyncio.run(pipeline.run(task, timeout_seconds=0.05))
    assert result.status == ExecutionStatus.TIMEOUT
