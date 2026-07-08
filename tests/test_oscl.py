"""Comprehensive integration and unit tests for the Operating System Control Layer (OSCL)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import uuid4

import pytest

from aion.core.event_bus import Event, EventBus
from aion.execution import (
    CancellationToken,
    ToolExecutionContext,
    ToolExecutionStatus,
    ToolManager,
)
from aion.oscl import (
    AccessibilityManager,
    ApplicationManager,
    ClipboardManager,
    DisplayManager,
    FocusManager,
    KeyboardManager,
    MouseManager,
    OperatingSystemManager,
    PermissionManager,
    PermissionPolicy,
    ProcessManager,
    SafetyPolicy,
    WindowManager,
    build_oscl_module,
)
from aion.oscl.tools import (
    ClickMouseTool,
    CloseAppTool,
    FocusWindowTool,
    LaunchAppTool,
    ListWindowsTool,
    MoveMouseTool,
    ReadClipboardTool,
    TypeKeyboardTool,
    WriteClipboardTool,
)


@pytest.fixture
def event_bus() -> EventBus:
    return EventBus()


@pytest.fixture
def safety_policy() -> SafetyPolicy:
    # Enable simulation mode for safe headless testing
    return SafetyPolicy(simulation=True)


@pytest.fixture
def os_manager(event_bus: EventBus, safety_policy: SafetyPolicy) -> OperatingSystemManager:
    return OperatingSystemManager(event_bus=event_bus, safety_policy=safety_policy)


def test_safety_policy() -> None:
    policy = SafetyPolicy(dry_run=True)
    assert not policy.should_execute("mouse_click", {})

    policy2 = SafetyPolicy(dry_run=False)
    assert policy2.should_execute("mouse_click", {})

    calls = []

    def confirm_hook(op: str, params: dict[str, Any]) -> bool:
        calls.append((op, params))
        return False

    policy3 = SafetyPolicy(confirmation_hook=confirm_hook)
    assert not policy3.should_execute("kill_process", {"pid": 123})
    assert len(calls) == 1


def test_permission_manager() -> None:
    pm = PermissionManager()
    assert pm.check_permission("launch_application", {})

    pm.set_policy("launch_application", PermissionPolicy.DENY)
    assert not pm.check_permission("launch_application", {})

    pm.set_policy("kill_process", PermissionPolicy.CONFIRM)
    assert pm.check_permission("kill_process", {"pid": 999})


def test_input_dispatcher_simulation(event_bus: EventBus) -> None:
    async def run_test():
        pm = PermissionManager()
        policy = SafetyPolicy(simulation=True)
        manager = OperatingSystemManager(event_bus=event_bus, safety_policy=policy)

        events_received = []

        async def on_event(event: Event) -> None:
            events_received.append(event)

        event_bus.subscribe(on_event, event_name="MouseMoved")
        await event_bus.start()

        res = await manager.move_mouse(100, 200, smooth=False)
        assert res is None

        await asyncio.sleep(0.05)
        assert len(events_received) == 1
        assert events_received[0].payload == {"x": 100, "y": 200, "smooth": False}

        await event_bus.shutdown()

    asyncio.run(run_test())


def test_display_manager() -> None:
    dm = DisplayManager()
    monitors = dm.list_monitors()
    assert len(monitors) >= 1
    primary = dm.get_primary_monitor()
    assert primary.is_primary

    bounds = dm.get_virtual_desktop_bounds()
    assert bounds[2] > bounds[0]
    assert bounds[3] > bounds[1]
    assert dm.get_scaling_factor() == 1.0


def test_process_manager() -> None:
    pm = ProcessManager()
    procs = pm.list_processes()
    assert len(procs) >= 1

    found = pm.find_process(procs[0].name)
    assert len(found) >= 1
    assert any(p.pid == procs[0].pid for p in found)

    res = pm.kill_process(99999)
    assert isinstance(res, bool)


def test_application_manager() -> None:
    pm = ProcessManager()
    am = ApplicationManager(process_manager=pm)
    am.register_application("test_app", "test_app.exe")

    apps = am.get_registered_applications()
    assert "test_app" in apps
    assert not am.is_running("nonexistent_app")

    pid = am.launch_application("test_app")
    assert pid is None or isinstance(pid, int)


def test_window_manager() -> None:
    wm = WindowManager()
    wins = wm.list_windows()
    assert len(wins) >= 1

    active = wm.get_active_window()
    assert active is not None

    found = wm.find_windows(wins[0].title)
    assert len(found) >= 1


def test_mouse_keyboard_clipboard_managers() -> None:
    async def run_test():
        cb = ClipboardManager()
        cb.write_text("Hello AION")
        assert cb.read_text() == "Hello AION"
        assert cb.get_history() == ["Hello AION"]

        cb.clear()
        assert cb.read_text() == ""

        mouse = MouseManager()
        pos = mouse.get_position()
        assert isinstance(pos, tuple)
        assert len(pos) == 2

        mouse.move_to(50, 50)
        await mouse.move_to_smooth(60, 60, duration_seconds=0.01)

        keyboard = KeyboardManager(clipboard_manager=cb)
        keyboard.press_key("ctrl")
        assert "ctrl" in keyboard.get_pressed_keys()
        keyboard.release_key("ctrl")
        assert "ctrl" not in keyboard.get_pressed_keys()

    asyncio.run(run_test())


def test_focus_and_accessibility() -> None:
    wm = WindowManager()
    pm = ProcessManager()
    focus = FocusManager(window_manager=wm, process_manager=pm)

    focused_win = focus.get_focused_window()
    assert focused_win is not None

    details = focus.get_input_ownership_details()
    assert "focused_hwnd" in details

    am = AccessibilityManager()
    elems = am.query_elements(123)
    assert len(elems) >= 2
    assert am.find_element_by_name(123, "Submit") is not None


def test_operating_system_manager_diagnostics(event_bus: EventBus) -> None:
    policy = SafetyPolicy(simulation=True)
    manager = OperatingSystemManager(event_bus=event_bus, safety_policy=policy)

    diag = manager.get_diagnostics()
    assert "mouse_position" in diag
    assert "focused_state" in diag
    assert "safety_mode" in diag
    assert diag["safety_mode"]["simulation"] is True


def test_oscl_tools_execution(event_bus: EventBus) -> None:
    async def run_test():
        policy = SafetyPolicy(simulation=True)
        manager = OperatingSystemManager(event_bus=event_bus, safety_policy=policy)
        logger = logging.getLogger("test")

        # 1. Move Mouse Tool
        move_tool = MoveMouseTool(manager)
        ctx1 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"x": 500, "y": 600, "smooth": False},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res1 = await move_tool.execute(ctx1)
        assert res1.status == ToolExecutionStatus.SUCCESS
        assert "moved" in res1.output

        # 2. Click Mouse Tool
        click_tool = ClickMouseTool(manager)
        ctx2 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"button": "left", "x": 100, "y": 100},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res2 = await click_tool.execute(ctx2)
        assert res2.status == ToolExecutionStatus.SUCCESS

        # 3. Type Keyboard Tool
        type_tool = TypeKeyboardTool(manager)
        ctx3 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"text": "AION typing test"},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res3 = await type_tool.execute(ctx3)
        assert res3.status == ToolExecutionStatus.SUCCESS

        # 4. Clipboard Tools
        write_tool = WriteClipboardTool(manager)
        ctx4 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"text": "tool clipboard text"},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res4 = await write_tool.execute(ctx4)
        assert res4.status == ToolExecutionStatus.SUCCESS

        read_tool = ReadClipboardTool(manager)
        ctx5 = ToolExecutionContext(
            execution_id=uuid4(),
            request={},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res5 = await read_tool.execute(ctx5)
        assert res5.status == ToolExecutionStatus.SUCCESS
        assert res5.output == "simulated_success"

        # 5. List Windows Tool
        list_tool = ListWindowsTool(manager)
        ctx6 = ToolExecutionContext(
            execution_id=uuid4(),
            request={},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res6 = await list_tool.execute(ctx6)
        assert res6.status == ToolExecutionStatus.SUCCESS
        assert len(res6.output) >= 1

        # 6. Focus Window Tool
        focus_tool = FocusWindowTool(manager)
        ctx7 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"hwnd": res6.output[0]["hwnd"]},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res7 = await focus_tool.execute(ctx7)
        assert res7.status == ToolExecutionStatus.SUCCESS

    asyncio.run(run_test())


def test_build_oscl_module_registrations(event_bus: EventBus) -> None:
    async def run_test():
        from aion.config.settings import RuntimeSettings

        settings = RuntimeSettings()
        tool_manager = ToolManager(event_bus=event_bus)

        module = build_oscl_module(
            settings=settings,
            event_bus=event_bus,
            tool_manager=tool_manager,
        )
        assert module.info.name == "oscl"
        assert module.status() == "stopped"

        module.start()
        assert module.status() == "running"

        await asyncio.sleep(0.05)

        assert tool_manager.registry.has("oscl_move_mouse")
        assert tool_manager.registry.has("oscl_click_mouse")
        assert tool_manager.registry.has("oscl_type_keyboard")
        assert tool_manager.registry.has("oscl_read_clipboard")
        assert tool_manager.registry.has("oscl_write_clipboard")
        assert tool_manager.registry.has("oscl_launch_app")
        assert tool_manager.registry.has("oscl_close_app")
        assert tool_manager.registry.has("oscl_list_windows")
        assert tool_manager.registry.has("oscl_focus_window")

        module.stop()
        assert module.status() == "stopped"

    asyncio.run(run_test())
