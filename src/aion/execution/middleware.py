"""Execution middleware — logging, timeout, and retry wrappers."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable, Awaitable

from .models import ExecutionContext, ExecutionResult


# Middleware callable type: wraps the next handler
MiddlewareHandler = Callable[[ExecutionContext], Awaitable[ExecutionResult]]


# ---------------------------------------------------------------------------
# Logging middleware
# ---------------------------------------------------------------------------


def logging_middleware(
    next_handler: MiddlewareHandler,
    *,
    logger: logging.Logger | None = None,
) -> MiddlewareHandler:
    """Log entry and exit for every execution call."""

    _log = logger or logging.getLogger("aion.execution.middleware.logging")

    async def handler(context: ExecutionContext) -> ExecutionResult:
        task = context.task
        _log.info(
            "Executing agent='%s' task_id=%s intent='%s' request='%.80s'",
            task.agent,
            task.task_id,
            task.intent,
            task.raw_request,
        )
        t0 = time.perf_counter()
        result = await next_handler(context)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _log.info(
            "Execution done agent='%s' task_id=%s status=%s elapsed_ms=%.1f retries=%d",
            task.agent,
            task.task_id,
            result.status.value,
            elapsed_ms,
            result.retries_used,
        )
        return result

    return handler


# ---------------------------------------------------------------------------
# Timeout middleware
# ---------------------------------------------------------------------------


def timeout_middleware(next_handler: MiddlewareHandler) -> MiddlewareHandler:
    """Wrap execution in asyncio.wait_for using context.timeout_seconds."""

    async def handler(context: ExecutionContext) -> ExecutionResult:
        if context.timeout_seconds <= 0:
            return await next_handler(context)
        try:
            return await asyncio.wait_for(
                next_handler(context), timeout=context.timeout_seconds
            )
        except asyncio.TimeoutError:
            return ExecutionResult.timeout(
                task_id=context.task.task_id,
                agent=context.task.agent,
                timeout_seconds=context.timeout_seconds,
            )

    return handler


# ---------------------------------------------------------------------------
# Retry middleware
# ---------------------------------------------------------------------------


def retry_middleware(
    next_handler: MiddlewareHandler,
    *,
    logger: logging.Logger | None = None,
) -> MiddlewareHandler:
    """Retry failed, retryable executions up to context.max_retries times."""

    _log = logger or logging.getLogger("aion.execution.middleware.retry")

    async def handler(context: ExecutionContext) -> ExecutionResult:
        task = context.task
        attempts = 0
        last_result: ExecutionResult | None = None

        while attempts <= context.max_retries:
            result = await next_handler(context)
            last_result = result

            if result.succeeded or result.is_terminal_failure:
                return result

            if not task.retryable or attempts >= context.max_retries:
                return result

            attempts += 1
            _log.warning(
                "Retrying agent='%s' task_id=%s attempt=%d/%d status=%s",
                task.agent,
                task.task_id,
                attempts,
                context.max_retries,
                result.status.value,
            )
            if context.retry_delay_seconds > 0:
                await asyncio.sleep(context.retry_delay_seconds)

        # Should not reach here, but satisfy type checker
        return last_result  # type: ignore[return-value]

    return handler


# ---------------------------------------------------------------------------
# Cancellation middleware
# ---------------------------------------------------------------------------


def cancellation_middleware(next_handler: MiddlewareHandler) -> MiddlewareHandler:
    """Convert asyncio.CancelledError into a structured CANCELLED result."""

    async def handler(context: ExecutionContext) -> ExecutionResult:
        try:
            return await next_handler(context)
        except asyncio.CancelledError:
            return ExecutionResult.cancelled(
                task_id=context.task.task_id,
                agent=context.task.agent,
            )

    return handler
