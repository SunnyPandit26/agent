"""Tool wrappers for the AION UI Automation Layer registered under the Tool Framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

from ..execution import Tool, ToolDescriptor, ToolExecutionContext, ToolExecutionResult, ToolExecutionStatus
from .manager import UIAutomationManager
from .locator import UIQuery, UIElement


class UITool(Tool):
    """Base class providing default lifecycle and validation implementations for UI tools."""

    async def initialize(self) -> None:
        pass

    async def cancel(self, execution_id: UUID) -> None:
        pass

    async def cleanup(self) -> None:
        pass

    async def health_check(self) -> tuple[bool, str]:
        return True, "healthy"

    def validate_request(self, request_data: Any) -> tuple[bool, str | None]:
        return True, None

    def validate_response(self, response_data: Any) -> tuple[bool, str | None]:
        return True, None


class UIFindElementTool(UITool):
    """Tool to locate a UI element inside a target window."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_find_element",
            description="Locate a user interface element matching query filters.",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "required": ["hwnd"],
                "properties": {
                    "hwnd": {"type": "integer"},
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                    "automation_id": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        hwnd = context.request["hwnd"]
        q = UIQuery(
            name=context.request.get("name"),
            role=context.request.get("role"),
            automation_id=context.request.get("automation_id"),
            text=context.request.get("text"),
        )

        elem = await self._manager.find_element(hwnd, q)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output={
                "id": elem.id,
                "name": elem.name,
                "role": elem.role,
                "bounds": elem.bounds,
            },
        )


class UIClickTool(UITool):
    """Tool to perform mouse click and hover events relative to an element."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_click",
            description="Click or hover a user interface element.",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "required": ["element_id", "hwnd"],
                "properties": {
                    "element_id": {"type": "string"},
                    "hwnd": {"type": "integer"},
                    "action": {"type": "string", "enum": ["click", "double_click", "hover"], "default": "click"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        element_id = context.request["element_id"]
        hwnd = context.request["hwnd"]
        action = context.request.get("action", "click")
        button = context.request.get("button", "left")

        # Resolve element
        q = UIQuery(automation_id=element_id)
        elem = await self._manager.find_element(hwnd, q)

        # Trigger interaction
        await self._manager.execute_interaction(action, elem, button=button)

        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output=f"Executed action '{action}' on element '{elem.name}'",
        )


class UITypeTool(UITool):
    """Tool to type text or trigger keyboard shortcuts."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_type",
            description="Type a text string or keyboard keys into the active window.",
            permissions=frozenset({"keyboard_input"}),
            configuration_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "shortcut": {"type": "array", "items": {"type": "string"}},
                    "paste": {"type": "boolean", "default": False},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        text = context.request.get("text")
        shortcut = context.request.get("shortcut")
        paste = context.request.get("paste", False)

        if text:
            action = "paste" if paste else "type"
            await self._manager.execute_interaction(action, text)
        elif shortcut:
            await self._manager.execute_interaction("shortcut", shortcut)

        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Keyboard inputs executed successfully",
        )


class UIScrollTool(UITool):
    """Tool to scroll the screen or window elements."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_scroll",
            description="Scroll the view vertically by clicks.",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "required": ["clicks"],
                "properties": {
                    "clicks": {"type": "integer"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        clicks = context.request["clicks"]
        await self._manager.execute_interaction("scroll", clicks)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Scrolled screen vertically",
        )


class UILaunchAppTool(UITool):
    """Tool to launch registered programs or scripts."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_launch_app",
            description="Launch a desktop application.",
            permissions=frozenset({"launch_application"}),
            configuration_schema={
                "type": "object",
                "required": ["app_name"],
                "properties": {
                    "app_name": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        app_name = context.request["app_name"]
        args = context.request.get("args")

        pid = await self._manager.execute_interaction("launch", app_name, args)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output={"pid": pid},
        )


class UIFocusWindowTool(UITool):
    """Tool to focus and bring a window into foreground."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_focus_window",
            description="Set foreground window focus.",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "required": ["hwnd"],
                "properties": {
                    "hwnd": {"type": "integer"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        hwnd = context.request["hwnd"]
        await self._manager.execute_interaction("focus", hwnd)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Window focused successfully",
        )


class UIScreenshotTool(UITool):
    """Tool to capture and save fullscreen images."""

    def __init__(self, manager: UIAutomationManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="ui_screenshot",
            description="Capture a screen snapshot.",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "required": ["target_dir"],
                "properties": {
                    "target_dir": {"type": "string"},
                    "filename": {"type": "string", "default": "screenshot.png"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        target_dir = Path(context.request["target_dir"])
        filename = context.request.get("filename", "screenshot.png")

        path = await self._manager.capture_screenshot(target_dir, filename)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output=str(path),
        )
