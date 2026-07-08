"""Comprehensive unit, integration, recovery, stress, and tool execution tests for AION UI Automation."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from uuid import uuid4

import pytest

from aion.core.event_bus import Event, EventBus
from aion.execution import CancellationToken, ToolExecutionContext, ToolExecutionStatus, ToolManager
from aion.oscl import OperatingSystemManager, SafetyPolicy
from aion.ui.locator import UIElement, UIElementLocator, UIQuery
from aion.ui.manager import UIAutomationManager
from aion.ui.module import build_ui_module
from aion.ui.recovery import RecoveryEngine, RetryEngine
from aion.ui.tools import UIClickTool, UIFindElementTool, UIFocusWindowTool, UILaunchAppTool, UIScreenshotTool, UIScrollTool, UITypeTool


@pytest.fixture
def event_bus() -> EventBus:
    return EventBus()


@pytest.fixture
def safety_policy() -> SafetyPolicy:
    return SafetyPolicy(simulation=True)


@pytest.fixture
def os_manager(event_bus: EventBus, safety_policy: SafetyPolicy) -> OperatingSystemManager:
    return OperatingSystemManager(event_bus=event_bus, safety_policy=safety_policy)


@pytest.fixture
def ui_manager(os_manager: OperatingSystemManager, event_bus: EventBus) -> UIAutomationManager:
    return UIAutomationManager(os_manager=os_manager, event_bus=event_bus)


# ---------------------------------------------------------------------------
# 1. UI Session Management Tests
# ---------------------------------------------------------------------------
def test_ui_session_management(ui_manager: UIAutomationManager) -> None:
    session = ui_manager.session_manager.create_session()
    assert session.session_id is not None
    assert ui_manager.session_manager.get_active_session() == session

    session.log_interaction("click", {"x": 100, "y": 200}, "success")
    assert len(session.interaction_history) == 1
    assert session.interaction_history[0]["action"] == "click"

    ui_manager.session_manager.end_session(session.session_id)
    assert ui_manager.session_manager.get_active_session() is None


# ---------------------------------------------------------------------------
# 2. Window and Element Locator Tests
# ---------------------------------------------------------------------------
def test_window_locator(ui_manager: UIAutomationManager) -> None:
    focused = ui_manager.window_locator.get_focused_window()
    assert focused is not None

    win = ui_manager.window_locator.find_window(title=focused.title)
    assert win is not None
    assert win.hwnd == focused.hwnd
    assert win.pid == focused.pid


def test_coordinate_mapping(ui_manager: UIAutomationManager) -> None:
    focused = ui_manager.window_locator.get_focused_window()
    assert focused is not None

    rx, ry = ui_manager.screen_mapper.map_percentage_to_absolute(0.5, 0.5)
    assert rx >= 0
    assert ry >= 0

    coords = ui_manager.screen_mapper.map_relative_to_window(focused.hwnd, 50, 50)
    assert coords is not None
    ax, ay = coords
    assert ax == focused.x + 50
    assert ay == focused.y + 50


def test_element_locators(ui_manager: UIAutomationManager) -> None:
    focused = ui_manager.window_locator.get_focused_window()
    assert focused is not None

    # 1. Accessibility Locator
    q1 = UIQuery(name="Submit")
    elems = ui_manager.element_locator.locate_elements(focused.hwnd, q1)
    assert len(elems) == 1
    assert elems[0].name == "Submit"
    assert elems[0].role == "Button"

    # 2. OCR Locator
    q2 = UIQuery(text="Input")
    elems2 = ui_manager.element_locator.locate_elements(focused.hwnd, q2)
    assert len(elems2) == 1
    assert "Input" in elems2[0].name

    # 3. Visual Locator
    q3 = UIQuery(visual_template_path="icons/submit_btn.png")
    elems3 = ui_manager.element_locator.locate_elements(focused.hwnd, q3)
    assert len(elems3) == 1
    assert elems3[0].name == "Submit"


# ---------------------------------------------------------------------------
# 3. Relative Position Filters & Proximity Sorting
# ---------------------------------------------------------------------------
def test_relative_position_locator(ui_manager: UIAutomationManager) -> None:
    focused = ui_manager.window_locator.get_focused_window()
    assert focused is not None

    q = UIQuery(
        role="Edit",
        relative_to="auto_submit",
        relative_direction="below",
        relative_distance=150,
    )
    elems = ui_manager.element_locator.locate_elements(focused.hwnd, q)
    assert len(elems) == 1
    assert elems[0].name == "Input Field"


# ---------------------------------------------------------------------------
# 4. Interaction Engine & Event Broadcasting
# ---------------------------------------------------------------------------
def test_interaction_engine_actions(ui_manager: UIAutomationManager, event_bus: EventBus) -> None:
    async def run_test():
        events = []

        async def on_event(event: Event) -> None:
            events.append(event)

        event_bus.subscribe(on_event, event_name="InteractionStarted")
        event_bus.subscribe(on_event, event_name="InteractionFinished")
        await event_bus.start()

        elem = UIElement(name="TestSubmit", role="Button", bounds=(10, 10, 50, 50))
        await ui_manager.execute_interaction("click", elem, button="left")

        await asyncio.sleep(0.05)
        assert len(events) == 2
        assert events[0].name == "InteractionStarted"
        assert events[1].name == "InteractionFinished"
        assert events[1].payload["status"] == "success"

        await event_bus.shutdown()

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 5. Retry and Recovery Engine Tests
# ---------------------------------------------------------------------------
def test_retry_engine_backoff(event_bus: EventBus) -> None:
    async def run_test():
        await event_bus.start()
        retry_engine = RetryEngine(event_bus=event_bus)
        calls = []

        async def failing_task():
            calls.append(1)
            raise ValueError("Task Failed")

        with pytest.raises(RuntimeError):
            await retry_engine.execute_with_retry(failing_task, max_retries=3, initial_delay=0.01)

        assert len(calls) == 3
        await event_bus.shutdown()

    asyncio.run(run_test())


def test_recovery_engine_locators(ui_manager: UIAutomationManager, event_bus: EventBus) -> None:
    async def run_test():
        focused = ui_manager.window_locator.get_focused_window()
        assert focused is not None

        events = []

        async def on_event(event: Event) -> None:
            events.append(event)

        event_bus.subscribe(on_event, event_name="RecoveryTriggered")
        await event_bus.start()

        # Recovery Strategy: Search by missing Automation ID falls back to matching text
        query = UIQuery(automation_id="auto_submit")
        recovered = await ui_manager.recovery_engine.recover_element(focused.hwnd, query)
        assert recovered is not None
        assert recovered.name == "Submit"

        await asyncio.sleep(0.05)
        assert len(events) == 1
        assert events[0].payload["recovery_type"] == "alternative_locators"

        await event_bus.shutdown()

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 6. Screenshot & OCR Verification
# ---------------------------------------------------------------------------
def test_screenshot_and_ocr(ui_manager: UIAutomationManager, tmp_path: Path) -> None:
    async def run_test():
        screenshot_path = await ui_manager.capture_screenshot(tmp_path, "test_shot.png")
        assert screenshot_path.exists()

        words = await ui_manager.perform_ocr(screenshot_path)
        assert len(words) > 0
        assert any(w.text == "Submit" for w in words)

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 7. UI Automation Manager Diagnostics
# ---------------------------------------------------------------------------
def test_manager_diagnostics(ui_manager: UIAutomationManager) -> None:
    async def run_test():
        focused = ui_manager.window_locator.get_focused_window()
        assert focused is not None

        elem = UIElement(name="TargetBtn", role="Button", bounds=(50, 50, 20, 20))
        await ui_manager.execute_interaction("click", elem)

        diag = ui_manager.get_diagnostics()
        assert diag["focused_window"]["hwnd"] == focused.hwnd
        assert diag["last_click"]["element_name"] == "TargetBtn"
        assert diag["ocr_status"] == "active"
        assert diag["interaction_queue"]["history_length"] > 0

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 8. Tool Suite Integration Tests
# ---------------------------------------------------------------------------
def test_ui_automation_tools(ui_manager: UIAutomationManager) -> None:
    async def run_test():
        focused = ui_manager.window_locator.get_focused_window()
        assert focused is not None
        logger = logging.getLogger("test")

        # 1. UIFindElementTool
        find_tool = UIFindElementTool(ui_manager)
        ctx1 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"hwnd": focused.hwnd, "name": "Submit"},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res1 = await find_tool.execute(ctx1)
        assert res1.status == ToolExecutionStatus.SUCCESS
        assert res1.output["name"] == "Submit"

        # 2. UIClickTool
        click_tool = UIClickTool(ui_manager)
        ctx2 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"element_id": "auto_submit", "hwnd": focused.hwnd},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res2 = await click_tool.execute(ctx2)
        assert res2.status == ToolExecutionStatus.SUCCESS

        # 3. UITypeTool
        type_tool = UITypeTool(ui_manager)
        ctx3 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"text": "hello text input"},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res3 = await type_tool.execute(ctx3)
        assert res3.status == ToolExecutionStatus.SUCCESS

        # 4. UIScrollTool
        scroll_tool = UIScrollTool(ui_manager)
        ctx4 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"clicks": 5},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res4 = await scroll_tool.execute(ctx4)
        assert res4.status == ToolExecutionStatus.SUCCESS

        # 5. UILaunchAppTool
        launch_tool = UILaunchAppTool(ui_manager)
        ctx5 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"app_name": "calc.exe"},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res5 = await launch_tool.execute(ctx5)
        assert res5.status == ToolExecutionStatus.SUCCESS
        assert res5.output["pid"] == "simulated_success"

        # 6. UIFocusWindowTool
        focus_tool = UIFocusWindowTool(ui_manager)
        ctx6 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"hwnd": focused.hwnd},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res6 = await focus_tool.execute(ctx6)
        assert res6.status == ToolExecutionStatus.SUCCESS

        # 7. UIScreenshotTool
        shot_tool = UIScreenshotTool(ui_manager)
        ctx7 = ToolExecutionContext(
            execution_id=uuid4(),
            request={"target_dir": "temp_shots"},
            cancellation_token=CancellationToken(),
            logger=logger,
        )
        res7 = await shot_tool.execute(ctx7)
        assert res7.status == ToolExecutionStatus.SUCCESS

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 9. UI Automation Module Lifecycle Tests
# ---------------------------------------------------------------------------
def test_ui_module_lifecycle(ui_manager: UIAutomationManager) -> None:
    async def run_test():
        from aion.config.settings import RuntimeSettings
        from aion.ui.module import UIAutomationModule

        settings = RuntimeSettings()
        event_bus = EventBus()
        os_mgr = OperatingSystemManager(event_bus=event_bus, safety_policy=SafetyPolicy(simulation=True))
        tool_mgr = ToolManager(event_bus=event_bus)

        module = build_ui_module(
            settings=settings,
            event_bus=event_bus,
            os_manager=os_mgr,
            tool_manager=tool_mgr,
        )
        assert isinstance(module, UIAutomationModule)
        assert module.status() == "stopped"

        module.start()
        assert module.status() == "running"

        module.stop()
        assert module.status() == "stopped"

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# 10. Concurrency and Resiliency Tests (Stress Tests)
# ---------------------------------------------------------------------------
def test_ui_stress_test(ui_manager: UIAutomationManager) -> None:
    async def run_test():
        focused = ui_manager.window_locator.get_focused_window()
        assert focused is not None

        # Trigger 50 rapid concurrent locator matches to verify lock/concurrency safety
        q = UIQuery(name="Submit")
        tasks = [asyncio.create_task(ui_manager.find_element(focused.hwnd, q)) for _ in range(50)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            assert isinstance(res, UIElement)
            assert res.name == "Submit"

    asyncio.run(run_test())
