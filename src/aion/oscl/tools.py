"""Universal Tool wrappers for Operating System Control Layer operations."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from ..execution import Tool, ToolDescriptor, ToolExecutionContext, ToolExecutionResult, ToolExecutionStatus
from .manager import OperatingSystemManager


class OSCLTool(Tool):
    """Base tool for all OSCL tools, providing standard default implementations for lifecycle and validation."""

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


class MoveMouseTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_move_mouse",
            description="Move mouse to screen coordinates",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "required": ["x", "y"],
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "smooth": {"type": "boolean", "default": True},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        x = context.request["x"]
        y = context.request["y"]
        smooth = context.request.get("smooth", True)

        await self._manager.move_mouse(x, y, smooth=smooth)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Mouse moved successfully",
        )


class ClickMouseTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_click_mouse",
            description="Click mouse button at current position or coordinates",
            permissions=frozenset({"mouse_click"}),
            configuration_schema={
                "type": "object",
                "properties": {
                    "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        button = context.request.get("button", "left")
        x = context.request.get("x")
        y = context.request.get("y")

        await self._manager.click_mouse(button, x, y)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Mouse clicked successfully",
        )


class TypeKeyboardTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_type_keyboard",
            description="Type a text string on the keyboard",
            permissions=frozenset({"keyboard_input"}),
            configuration_schema={
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        text = context.request["text"]
        await self._manager.type_keyboard_text(text)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Text typed successfully",
        )


class ReadClipboardTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_read_clipboard",
            description="Read text contents from the system clipboard",
            permissions=frozenset({"read_clipboard"}),
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        text = await self._manager.read_system_clipboard()
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output=text,
        )


class WriteClipboardTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_write_clipboard",
            description="Write text contents to the system clipboard",
            permissions=frozenset({"write_clipboard"}),
            configuration_schema={
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        text = context.request["text"]
        await self._manager.write_system_clipboard(text)
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output="Clipboard written successfully",
        )


class LaunchAppTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_launch_app",
            description="Launch a registered application or system command",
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

        pid = await self._manager.launch_app(app_name, args)
        if pid:
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=self.descriptor.name,
                status=ToolExecutionStatus.SUCCESS,
                output={"pid": pid},
            )
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.FAILED,
            error=f"Failed to launch app: {app_name}",
        )


class CloseAppTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_close_app",
            description="Close all running instances of an application",
            permissions=frozenset({"close_application"}),
            configuration_schema={
                "type": "object",
                "required": ["app_name"],
                "properties": {
                    "app_name": {"type": "string"},
                },
            },
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        app_name = context.request["app_name"]
        success = await self._manager.close_app(app_name)
        if success:
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=self.descriptor.name,
                status=ToolExecutionStatus.SUCCESS,
                output=f"Closed application: {app_name}",
            )
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.FAILED,
            error=f"Could not find or close application: {app_name}",
        )


class ListWindowsTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_list_windows",
            description="List all active desktop windows",
            permissions=frozenset({"mouse_click"}),
        )
        super().__init__(desc)

    async def execute(self, context: ToolExecutionContext) -> ToolExecutionResult:
        wins = self._manager.window_manager.list_windows()
        output = [
            {
                "hwnd": w.hwnd,
                "title": w.title,
                "class_name": w.class_name,
                "pid": w.pid,
                "bounds": {"x": w.x, "y": w.y, "width": w.width, "height": w.height},
                "is_visible": w.is_visible,
            }
            for w in wins
        ]
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.SUCCESS,
            output=output,
        )


class FocusWindowTool(OSCLTool):
    def __init__(self, manager: OperatingSystemManager) -> None:
        self._manager = manager
        desc = ToolDescriptor(
            name="oscl_focus_window",
            description="Bring target window to foreground and set focus",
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
        success = await self._manager.focus_window(hwnd)
        if success:
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=self.descriptor.name,
                status=ToolExecutionStatus.SUCCESS,
                output="Window focused successfully",
            )
        return ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=self.descriptor.name,
            status=ToolExecutionStatus.FAILED,
            error=f"Failed to focus window with HWND: {hwnd}",
        )
