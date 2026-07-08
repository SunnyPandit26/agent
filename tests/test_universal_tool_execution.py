"""Unit and integration tests for the Universal Tool Execution Framework."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4


from aion.core.event_bus import Event, EventBus
from aion.execution import (
    CancellationToken,
    Tool,
    ToolDescriptor,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolExecutionStatus,
    ToolLoader,
    ToolManager,
    ToolPermissionManager,
    ToolRegistry,
)


class DummyTool(Tool):
    """A highly versatile dummy tool implementation for verification."""

    def __init__(self, descriptor: ToolDescriptor) -> None:
        super().__init__(descriptor)
        self.initialized = False
        self.cleaned_up = False
        self.cancelled_executions: list[UUID] = []

    async def initialize(self) -> None:
        self.initialized = True

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        if context.request.get("should_fail"):
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=self.descriptor.name,
                status=ToolExecutionStatus.FAILED,
                error="Expected failure",
            )
        if context.request.get("sleep_seconds"):
            await asyncio.sleep(context.request["sleep_seconds"])
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output=context.request.get("input_val", context.request.get("val", "ok")),
        )

    async def cancel(self, execution_id: UUID) -> None:
        self.cancelled_executions.append(execution_id)

    async def cleanup(self) -> None:
        self.cleaned_up = True

    async def health_check(self) -> tuple[bool, str]:
        return True, "healthy"

    def validate_request(self, request_data: Any) -> tuple[bool, str | None]:
        if "bad_param" in request_data:
            return False, "bad_param not allowed"
        return True, None

    def validate_response(self, response_data: Any) -> tuple[bool, str | None]:
        if response_data == "invalid_output_val":
            return False, "invalid output value detected"
        return True, None


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


def test_tool_registry() -> None:
    """Registry should manage tool registration and lookup."""

    async def run_test():
        bus = EventBus()
        registry = ToolRegistry(event_bus=bus)

        desc = ToolDescriptor(name="dummy", description="A test dummy tool")
        tool = DummyTool(desc)

        await registry.register(tool)
        assert registry.has("dummy")
        assert registry.get("dummy") is tool
        assert registry.get_by_id(tool.descriptor.unique_id) is tool
        assert len(registry) == 1

        # Test iterator
        tools = list(registry)
        assert len(tools) == 1
        assert tools[0] is tool

        # Unregister
        assert registry.unregister("dummy") is tool
        assert not registry.has("dummy")

    asyncio.run(run_test())


def test_permission_manager() -> None:
    """PermissionManager should verify allowed and denied permissions, firing EventBus alerts."""

    async def run_test():
        bus = EventBus()
        events: list[Event] = []

        async def handler(event: Event) -> None:
            events.append(event)

        bus.subscribe(handler, event_name="PermissionRequested")
        bus.subscribe(handler, event_name="PermissionGranted")
        bus.subscribe(handler, event_name="PermissionDenied")

        pm = ToolPermissionManager(event_bus=bus, default_allowed={"filesystem"})
        exec_id = uuid4()

        # Authorized globally
        assert await pm.verify_permission("test_tool", "filesystem", exec_id)

        # Denied
        assert not await pm.verify_permission("test_tool", "network", exec_id)

        # Overridden for specific tool
        pm.grant_tool_permission("test_tool", "network")
        assert await pm.verify_permission("test_tool", "network", exec_id)

        # Revoked for specific tool
        pm.revoke_tool_permission("test_tool", "network")
        assert not await pm.verify_permission("test_tool", "network", exec_id)

        await bus.drain()
        await bus.shutdown()

        # Check triggered events
        event_names = [e.name for e in events]
        assert "PermissionRequested" in event_names
        assert "PermissionGranted" in event_names
        assert "PermissionDenied" in event_names

    asyncio.run(run_test())


def test_tool_validation() -> None:
    """ToolManager should perform pre-execution and post-execution validation checks."""

    async def run_test():
        manager = ToolManager()
        desc = ToolDescriptor(
            name="validated_tool",
            description="Testing schema validation",
            configuration_schema={
                "type": "object",
                "required": ["val"],
                "properties": {
                    "val": {"type": "string"},
                    "number": {"type": "integer"},
                },
            },
        )
        tool = DummyTool(desc)
        await manager.register_tool(tool) if hasattr(manager, "register_tool") else await manager.registry.register(tool)

        # Valid payload
        res = await manager.execute("validated_tool", {"val": "hello", "number": 123})
        assert res.succeeded
        assert res.output == "hello"

        # Missing required parameter
        res_missing = await manager.execute("validated_tool", {"number": 123})
        assert res_missing.status == ToolExecutionStatus.INVALID_INPUT
        assert "Missing required property: 'val'" in res_missing.error

        # Wrong type parameter
        res_type = await manager.execute("validated_tool", {"val": 123})
        assert res_type.status == ToolExecutionStatus.INVALID_INPUT
        assert "Expected string" in res_type.error

        # Custom validation hook input failure
        res_custom_in = await manager.execute("validated_tool", {"val": "ok", "bad_param": True})
        assert res_custom_in.status == ToolExecutionStatus.INVALID_INPUT
        assert "bad_param not allowed" in res_custom_in.error

        # Custom validation hook output failure
        res_custom_out = await manager.execute("validated_tool", {"val": "ok", "input_val": "invalid_output_val"})
        assert res_custom_out.status == ToolExecutionStatus.INVALID_OUTPUT
        assert "invalid output value detected" in res_custom_out.error

    asyncio.run(run_test())


def test_cancellation_manager() -> None:
    """Cancellation tokens should correctly trigger cancellation during tool execution."""

    async def run_test():
        manager = ToolManager()
        desc = ToolDescriptor(name="slow_tool", description="A slow dummy tool")
        tool = DummyTool(desc)
        await manager.registry.register(tool)

        exec_id = uuid4()
        task = asyncio.create_task(
            manager.execute("slow_tool", {"sleep_seconds": 2.0}, execution_id=exec_id)
        )

        await asyncio.sleep(0.05)
        # Cancel task
        await manager.cancellation_manager.cancel(exec_id)
        res = await task

        assert res.status == ToolExecutionStatus.CANCELLED
        assert "cancelled" in res.error.lower()

    asyncio.run(run_test())


def test_retry_and_timeout_middleware() -> None:
    """Execution pipeline should handle timeouts and retry recoverable failures."""

    async def run_test():
        manager = ToolManager()
        desc = ToolDescriptor(
            name="flaky_tool",
            description="Flaky dummy tool",
            timeout=5.0,
            retry_policy={"max_retries": 2, "delay_seconds": 0.01},
        )
        tool = DummyTool(desc)
        await manager.registry.register(tool)

        # Failure should retry and eventually fail
        res_fail = await manager.execute("flaky_tool", {"should_fail": True})
        assert res_fail.status == ToolExecutionStatus.FAILED
        assert manager.monitor.total_retries == 2

        # Register separate tool with very small timeout
        desc_timeout = ToolDescriptor(
            name="timeout_tool",
            description="Timeout dummy tool",
            timeout=0.05,
            retry_policy={"max_retries": 0, "delay_seconds": 0.0},
        )
        tool_timeout = DummyTool(desc_timeout)
        await manager.registry.register(tool_timeout)

        # Timeout should hit and report TIMEOUT
        res_timeout = await manager.execute("timeout_tool", {"sleep_seconds": 0.2})
        assert res_timeout.status == ToolExecutionStatus.TIMEOUT

    asyncio.run(run_test())


def test_execution_queue() -> None:
    """Queue should schedule tasks based on priority, supporting delayed execution and pause/resume."""

    async def run_test():
        manager = ToolManager(max_queue_concurrency=1)
        await manager.start()

        desc = ToolDescriptor(name="queued_tool", description="Queued dummy tool")
        tool = DummyTool(desc)
        await manager.registry.register(tool)

        # 1. Test Pause & FIFO/Priority Ordering
        manager.queue.pause()
        id_low = await manager.queue.enqueue("queued_tool", {"input_val": "low"}, priority=200)
        id_high = await manager.queue.enqueue("queued_tool", {"input_val": "high"}, priority=50)

        # Resume queue and wait for results
        manager.queue.resume()
        res_high = await manager.queue.wait_for_result(id_high)
        res_low = await manager.queue.wait_for_result(id_low)

        assert res_high.output == "high"
        assert res_low.output == "low"

        # 2. Test Delayed Execution
        id_delayed = await manager.queue.enqueue("queued_tool", {"input_val": "delayed"}, delay_seconds=0.1)
        res_delayed = await manager.queue.wait_for_result(id_delayed)
        assert res_delayed.succeeded

        # 3. Test background execution job
        id_bg = await manager.queue.enqueue("queued_tool", {"input_val": "bg"}, is_background=True)
        res_bg = await manager.queue.wait_for_result(id_bg)
        assert res_bg.output == "bg"

        await manager.shutdown()

    asyncio.run(run_test())


def test_sessions() -> None:
    """Sessions should track execution steps, logs, and progress."""

    async def run_test():
        manager = ToolManager()
        desc = ToolDescriptor(name="session_tool", description="Dummy tool")
        tool = DummyTool(desc)
        await manager.registry.register(tool)

        session_id = manager.create_session(parent_task="parent_task_id")
        res = await manager.execute("session_tool", {"input_val": "data"}, session_id=session_id)
        assert res.succeeded

        session = manager.get_session(session_id)
        assert session is not None
        assert len(session.child_tasks) == 1
        assert session.status == ToolExecutionStatus.SUCCESS
        assert len(session.logs) > 0
        assert session.progress == 100.0

    asyncio.run(run_test())


def test_dynamic_tool_loader() -> None:
    """ToolLoader should scan python files and register contained Tool implementations."""

    async def run_test():
        registry = ToolRegistry()
        loader = ToolLoader(registry)

        # Write a temporary tool implementation
        tool_code = """
from aion.execution import Tool, ToolDescriptor, ToolExecutionContext, ToolExecutionResult, ToolExecutionStatus
from typing import Any

class DynamicMathTool(Tool):
    def __init__(self, descriptor=None) -> None:
        desc = descriptor or ToolDescriptor(
            name="dynamic_math",
            description="Dynamic mathematical addition tool",
        )
        super().__init__(desc)

    async def initialize(self) -> None:
        pass

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        a = context.request.get("a", 0)
        b = context.request.get("b", 0)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output=a + b,
        )

    async def cancel(self, execution_id) -> None:
        pass

    async def cleanup(self) -> None:
        pass

    async def health_check(self) -> tuple[bool, str]:
        return True, "healthy"

    def validate_request(self, request_data: Any) -> tuple[bool, str | None]:
        return True, None

    def validate_response(self, response_data: Any) -> tuple[bool, str | None]:
        return True, None
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "dynamic_tool.py"
            file_path.write_text(tool_code, encoding="utf-8")

            # Load tool
            loaded = await loader.load_from_file(file_path)
            assert len(loaded) == 1
            assert registry.has("dynamicmathtool")

            # Test execution of loaded tool
            tool = registry.get("dynamicmathtool")
            context = ToolExecutionContext(
                execution_id=uuid4(),
                request={"a": 5, "b": 10},
                cancellation_token=CancellationToken(),
                logger=loader._logger,
            )
            res = await tool.execute(context)
            assert res.succeeded
            assert res.output == 15

    asyncio.run(run_test())


def test_diagnostics_integration() -> None:
    """AIRuntime should successfully expose tool manager state via RuntimeDiagnostics."""

    async def run_test():
        from aion.ai_runtime.manager import build_runtime
        from aion.ai_runtime.settings import AIRuntimeSettings

        settings = AIRuntimeSettings()
        runtime = build_runtime(settings)

        # Wire tool manager to runtime
        tool_manager = ToolManager(event_bus=EventBus())
        runtime.tool_manager = tool_manager

        desc = ToolDescriptor(name="diag_tool", description="A test dummy tool")
        tool = DummyTool(desc)
        await tool_manager.registry.register(tool)

        # Check diagnostics
        diags = runtime.diagnostics()
        assert "diag_tool" in diags.registered_tools
        assert diags.active_tool_executions == 0

        # Print diagnostics as lines
        lines = diags.as_lines()
        console_text = "\n".join(lines)
        assert "Universal Tool Execution Framework" in console_text
        assert "Registered Tools  : diag_tool" in console_text

    asyncio.run(run_test())
