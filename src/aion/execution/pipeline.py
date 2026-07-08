"""Execution Pipeline — the top-level orchestrator for agent dispatch.

Flow::

    ExecutionPipeline.run(task)
        ↓ capability validation
        ↓ executor lookup (returns NOT_IMPLEMENTED if absent)
        ↓ middleware chain: cancellation → retry → timeout → logging → executor
        ↓ ExecutionResult

The pipeline is the only entry-point for Brain to dispatch work to agents.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .base import BaseAgentExecutor
from .capability import CapabilityValidator
from .middleware import (
    MiddlewareHandler,
    cancellation_middleware,
    logging_middleware,
    retry_middleware,
    timeout_middleware,
)
from .models import ExecutionContext, ExecutionResult, ExecutionTask
from .registry import ExecutorRegistry


@dataclass(slots=True)
class ExecutionPipeline:
    """Central dispatcher: validates caps, finds executor, runs middleware chain.

    Parameters
    ----------
    registry:
        All registered :class:`BaseAgentExecutor` instances.
    validator:
        Optional capability validator.  If omitted, capability checks are
        skipped.
    timeout_seconds:
        Default per-task timeout.  Individual tasks may override via context.
    max_retries:
        Default retry budget.
    retry_delay_seconds:
        Seconds to sleep between retry attempts.
    logger:
        Optional custom logger.
    """

    registry: ExecutorRegistry
    validator: CapabilityValidator = field(default_factory=CapabilityValidator)
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_delay_seconds: float = 0.5
    _logger: logging.Logger = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._logger = logging.getLogger("aion.execution.pipeline")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        task: ExecutionTask,
        *,
        required_capabilities: frozenset[str] | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> ExecutionResult:
        """Dispatch *task* through the full middleware chain.

        Parameters
        ----------
        task:
            The work to execute.
        required_capabilities:
            Capability set the selected agent must provide.  If ``None``,
            no capability check is performed.
        timeout_seconds:
            Per-call override; falls back to the pipeline default.
        max_retries:
            Per-call override; falls back to the pipeline default.
        """
        effective_caps = required_capabilities or frozenset()
        effective_timeout = timeout_seconds if timeout_seconds is not None else self.timeout_seconds
        effective_retries = max_retries if max_retries is not None else self.max_retries

        # 1. Capability validation
        cap_error = self.validator.validate(task.agent, effective_caps, task.task_id)
        if cap_error is not None:
            return cap_error

        # 2. Executor lookup
        executor = self.registry.get(task.agent)
        if executor is None:
            self._logger.warning(
                "No executor registered for agent '%s' — returning NOT_IMPLEMENTED",
                task.agent,
            )
            return ExecutionResult.not_implemented(
                task_id=task.task_id,
                agent=task.agent,
                reason=(
                    f"Agent '{task.agent}' is not yet implemented. "
                    "No executor is registered for this agent."
                ),
            )

        # 3. Build context
        context = ExecutionContext(
            task=task,
            capabilities=effective_caps,
            timeout_seconds=effective_timeout,
            max_retries=effective_retries,
            retry_delay_seconds=self.retry_delay_seconds,
        )

        # 4. Build middleware chain (outermost → innermost)
        #    cancellation → retry → timeout → logging → executor.execute
        chain: MiddlewareHandler = executor.execute
        chain = logging_middleware(chain, logger=self._logger)
        chain = timeout_middleware(chain)
        chain = retry_middleware(chain, logger=self._logger)
        chain = cancellation_middleware(chain)

        return await chain(context)

    def register_executor(
        self,
        executor: BaseAgentExecutor,
        *,
        capabilities: frozenset[str] | None = None,
    ) -> None:
        """Register *executor* and optionally declare its capabilities."""
        self.registry.register(executor)
        if capabilities is not None:
            self.validator.declare(executor.agent_name, capabilities)
