"""Middleware pipeline layers for universal tool execution."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

from .tool_base import Tool
from .tool_models import ToolExecutionContext, ToolExecutionResult, ToolExecutionStatus
from .tool_validation import ToolExecutionValidator

# Type alias for tool middleware handler
ToolMiddlewareHandler = Callable[[ToolExecutionContext], Awaitable[ToolExecutionResult]]


def tool_logging_middleware(
    next_handler: ToolMiddlewareHandler,
    *,
    logger: logging.Logger | None = None,
) -> ToolMiddlewareHandler:
    """Logs tool execution details and duration statistics."""
    _log = logger or logging.getLogger("aion.execution.tool_middleware.logging")

    async def handler(context: ToolExecutionContext) -> ToolExecutionResult:
        tool_id = context.execution_metadata.get("tool_name", "unknown")
        _log.info(
            "Starting tool execution. tool=%s execution_id=%s request=%s",
            tool_id,
            context.execution_id,
            context.request,
        )
        t0 = time.perf_counter()
        result = await next_handler(context)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _log.info(
            "Finished tool execution. tool=%s execution_id=%s status=%s duration=%.2fms",
            tool_id,
            context.execution_id,
            result.status.value,
            elapsed_ms,
        )
        return result

    return handler


def tool_timeout_middleware(
    next_handler: ToolMiddlewareHandler,
    timeout_seconds: float,
) -> ToolMiddlewareHandler:
    """Applies execution timeouts and returns TIMEOUT status on timeout."""

    async def handler(context: ToolExecutionContext) -> ToolExecutionResult:
        if timeout_seconds <= 0:
            return await next_handler(context)
        try:
            return await asyncio.wait_for(next_handler(context), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            tool_id = context.execution_metadata.get("tool_name", "unknown")
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=tool_id,
                status=ToolExecutionStatus.TIMEOUT,
                error=f"Execution timed out after {timeout_seconds}s.",
            )

    return handler


def tool_retry_middleware(
    next_handler: ToolMiddlewareHandler,
    max_retries: int,
    delay_seconds: float,
    *,
    logger: logging.Logger | None = None,
) -> ToolMiddlewareHandler:
    """Retries execution on non-terminal errors up to a retry limit."""
    _log = logger or logging.getLogger("aion.execution.tool_middleware.retry")

    async def handler(context: ToolExecutionContext) -> ToolExecutionResult:
        import dataclasses
        attempts = 0
        tool_id = context.execution_metadata.get("tool_name", "unknown")
        last_result: ToolExecutionResult | None = None

        while attempts <= max_retries:
            result = await next_handler(context)
            last_result = result

            if result.succeeded:
                return dataclasses.replace(result, metadata={**result.metadata, "retries_used": attempts})

            # Terminal failures are not retryable
            if result.status in (
                ToolExecutionStatus.PERMISSION_DENIED,
                ToolExecutionStatus.INVALID_INPUT,
                ToolExecutionStatus.NOT_IMPLEMENTED,
                ToolExecutionStatus.CANCELLED,
            ):
                return dataclasses.replace(result, metadata={**result.metadata, "retries_used": attempts})

            if attempts >= max_retries:
                return dataclasses.replace(result, metadata={**result.metadata, "retries_used": attempts})

            attempts += 1
            _log.warning(
                "Retrying tool=%s execution_id=%s attempt=%d/%d delay=%.2fs status=%s error=%s",
                tool_id,
                context.execution_id,
                attempts,
                max_retries,
                delay_seconds,
                result.status.value,
                result.error,
            )
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        final_res = last_result or ToolExecutionResult(
            execution_id=context.execution_id,
            tool_id=tool_id,
            status=ToolExecutionStatus.FAILED,
            error="Exceeded retry limits.",
        )
        return dataclasses.replace(final_res, metadata={**final_res.metadata, "retries_used": attempts})

    return handler


def tool_cancellation_middleware(next_handler: ToolMiddlewareHandler) -> ToolMiddlewareHandler:
    """Listens for cancellation token requests or asyncio.CancelledError."""

    async def handler(context: ToolExecutionContext) -> ToolExecutionResult:
        tool_id = context.execution_metadata.get("tool_name", "unknown")

        if context.cancellation_token.is_cancelled:
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=tool_id,
                status=ToolExecutionStatus.CANCELLED,
                error="Cancelled prior to start.",
            )

        # Register callback to cancel execution if it's running
        task = asyncio.current_task()

        def cancel_task():
            if task:
                task.cancel()

        context.cancellation_token.register(cancel_task)

        try:
            result = await next_handler(context)
            if context.cancellation_token.is_cancelled:
                return ToolExecutionResult(
                    execution_id=context.execution_id,
                    tool_id=tool_id,
                    status=ToolExecutionStatus.CANCELLED,
                    error="Execution cancelled during run.",
                )
            return result
        except asyncio.CancelledError:
            if context.cancellation_token.is_cancelled:
                return ToolExecutionResult(
                    execution_id=context.execution_id,
                    tool_id=tool_id,
                    status=ToolExecutionStatus.CANCELLED,
                    error="Execution cancelled via asyncio cancellation.",
                )
            raise

    return handler


def tool_validation_middleware(
    next_handler: ToolMiddlewareHandler,
    tool: Tool,
    validator: ToolExecutionValidator,
) -> ToolMiddlewareHandler:
    """Performs input schema and permission verification before execution, and output validation after."""

    async def handler(context: ToolExecutionContext) -> ToolExecutionResult:
        tool_id = tool.descriptor.name

        # 1. Pre-execution checks
        pre_err = await validator.validate_pre_execution(tool, context.request, context.execution_id)
        if pre_err:
            status = ToolExecutionStatus.INVALID_INPUT
            if "Permission" in pre_err:
                status = ToolExecutionStatus.PERMISSION_DENIED
            return ToolExecutionResult(
                execution_id=context.execution_id,
                tool_id=tool_id,
                status=status,
                error=pre_err,
            )

        # 2. Execute
        t0 = time.perf_counter()
        result = await next_handler(context)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Preserve the status of the output unless validation fails
        if result.succeeded:
            # 3. Post-execution checks
            post_err = validator.validate_post_execution(tool, result, elapsed_ms)
            if post_err:
                return ToolExecutionResult(
                    execution_id=context.execution_id,
                    tool_id=tool_id,
                    status=ToolExecutionStatus.INVALID_OUTPUT,
                    error=post_err,
                )

        return result

    return handler
