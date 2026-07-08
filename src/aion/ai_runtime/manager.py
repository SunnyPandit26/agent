"""AI Runtime Manager — the top-level facade that owns all sub-services.

This is the only object that the Brain and the rest of AION interact with.
The Brain calls::

    result = await runtime.infer(CapabilityRequest(capability="chat", prompt="..."))

It never sees model names, providers, or any Ollama-specific detail.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .health import HealthMonitor
from .inference import InferenceManager
from .lifecycle import ModelLifecycleManager
from .models import (
    CapabilityRequest,
    InferenceResult,
    RuntimeDiagnostics,
)
from .provider_manager import ProviderManager
from aion.execution.tool_models import ToolExecutionStatus
from .queue import ExecutionQueue
from .registry import ModelRegistry
from .resource_manager import ResourceManager
from .router import CapabilityRouter
from .scheduler import ModelScheduler
from .settings import AIRuntimeSettings
from .telemetry import TelemetryManager


@dataclass(slots=True)
class AIRuntime:
    """Provider-agnostic AI model runtime for AION.

    Construction should go through :func:`build_runtime` rather than
    calling this constructor directly.
    """

    settings: AIRuntimeSettings
    registry: ModelRegistry
    provider_manager: ProviderManager
    resource_manager: ResourceManager
    lifecycle: ModelLifecycleManager
    scheduler: ModelScheduler
    router: CapabilityRouter
    inference_manager: Any
    execution_queue: ExecutionQueue
    telemetry: TelemetryManager
    health_monitor: HealthMonitor
    tool_manager: Any = None
    _os_manager: Any = None
    _ui_manager: Any = None
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("aion.ai_runtime")
    )
    _started: bool = field(default=False, init=False)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start all background services."""
        if self._started:
            return
        await self.resource_manager.start()
        await self.scheduler.start()
        await self.execution_queue.start()
        await self.health_monitor.start()
        if self.tool_manager is not None:
            await self.tool_manager.start()
        self._started = True
        self._logger.info(
            "AI Runtime started — %d model(s) registered, providers=%s",
            len(self.registry),
            self.provider_manager.names(),
        )

    async def stop(self) -> None:
        """Stop all background services gracefully."""
        if not self._started:
            return
        if self.tool_manager is not None:
            await self.tool_manager.shutdown()
        await self.health_monitor.stop()
        await self.execution_queue.stop()
        await self.scheduler.stop()
        await self.resource_manager.stop()
        self._started = False
        self._logger.info("AI Runtime stopped.")

    # ------------------------------------------------------------------
    # Brain-facing API
    # ------------------------------------------------------------------

    async def infer(self, request: CapabilityRequest) -> InferenceResult:
        """Execute an inference request through the queue.

        This is the only method the Brain and execution agents call.
        """
        return await self.execution_queue.submit(request)

    async def infer_direct(self, request: CapabilityRequest) -> InferenceResult:
        """Execute inference bypassing the queue (for internal/high-priority use)."""
        return await self.inference_manager.infer(request)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def diagnostics(self) -> RuntimeDiagnostics:
        """Collect a full diagnostics snapshot."""
        loaded = self.registry.loaded()
        all_records = self.registry.all()

        model_states = {r.name: r.state.value for r in all_records}
        loaded_names = tuple(r.name for r in loaded)
        load_times = {r.name: r.load_duration_seconds for r in all_records if r.load_duration_seconds > 0}

        keep_alive_remaining: dict[str, float] = {}
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        for r in loaded:
            if r.keep_alive_seconds > 0:
                ref = r.last_used_at or r.load_completed_at
                if ref:
                    elapsed = (now - ref).total_seconds()
                    remaining = max(0.0, r.keep_alive_seconds - elapsed)
                    keep_alive_remaining[r.name] = remaining

        provider_health = {
            name: result.healthy
            for name, result in self.health_monitor.results.items()
        }

        resources = self.resource_manager.latest

        current_complexity = "UNKNOWN"
        selected_strategy = "SINGLE"
        selected_model = "UNKNOWN"
        fallback_used = False
        confidence = 1.0
        cache_hits = 0
        cache_misses = 0
        execution_time_ms = 0.0

        from .adaptive import AdaptiveInferenceManager
        if isinstance(self.inference_manager, AdaptiveInferenceManager):
            current_complexity = self.inference_manager.last_complexity
            selected_strategy = self.inference_manager.last_strategy
            selected_model = self.inference_manager.last_model
            fallback_used = self.inference_manager.last_fallback_used
            confidence = self.inference_manager.last_confidence
            cache_hits = self.inference_manager.cache_manager.hits
            cache_misses = self.inference_manager.cache_manager.misses
            execution_time_ms = self.inference_manager.last_duration_ms

        # Tool metrics
        registered_tools = ()
        loaded_tools = ()
        active_tool_executions = 0
        tool_queue_depth = 0
        running_tool_tasks = 0
        completed_tool_tasks = 0
        failed_tool_tasks = 0
        avg_tool_execution_time_ms = 0.0
        permission_requests = 0

        if self.tool_manager is not None:
            registered_tools = tuple(t.descriptor.name for t in self.tool_manager.registry.list_tools())
            loaded_tools = tuple(t.descriptor.name for t in self.tool_manager.registry.list_tools() if t.descriptor.health_status.value == "healthy")
            active_tool_executions = len(self.tool_manager.queue._running_executions)
            tool_queue_depth = self.tool_manager.queue.size
            running_tool_tasks = active_tool_executions
            completed_tool_tasks = self.tool_manager.monitor.status_counts.get(ToolExecutionStatus.SUCCESS, 0)
            failed_tool_tasks = self.tool_manager.monitor.status_counts.get(ToolExecutionStatus.FAILED, 0)
            avg_tool_execution_time_ms = self.tool_manager.monitor.average_runtime_ms
            permission_requests = self.tool_manager.permission_manager.request_count

        os_diag = {}
        if self._os_manager is not None:
            os_diag = self._os_manager.get_diagnostics()

        ui_diag = {}
        if self._ui_manager is not None:
            ui_diag = self._ui_manager.get_diagnostics()

        return RuntimeDiagnostics(
            loaded_models=loaded_names,
            model_states=model_states,
            active_requests=self.inference_manager.active_requests,
            queue_depth=self.execution_queue.depth,
            resources=resources,
            provider_health=provider_health,
            total_inferences=self.telemetry.total_inferences,
            total_errors=self.telemetry.total_errors,
            slow_inferences=self.telemetry.slow_inferences,
            recent_load_times=load_times,
            keep_alive_remaining=keep_alive_remaining,
            current_complexity=current_complexity,
            selected_strategy=selected_strategy,
            selected_model=selected_model,
            fallback_used=fallback_used,
            confidence=confidence,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            execution_time_ms=execution_time_ms,
            registered_tools=registered_tools,
            loaded_tools=loaded_tools,
            active_tool_executions=active_tool_executions,
            tool_queue_depth=tool_queue_depth,
            running_tool_tasks=running_tool_tasks,
            completed_tool_tasks=completed_tool_tasks,
            failed_tool_tasks=failed_tool_tasks,
            avg_tool_execution_time_ms=avg_tool_execution_time_ms,
            permission_requests=permission_requests,
            os_diagnostics=os_diag,
            ui_diagnostics=ui_diag,
        )

    def print_diagnostics(self) -> None:
        """Print diagnostics to stdout."""
        for line in self.diagnostics().as_lines():
            print(line)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_runtime(
    settings: AIRuntimeSettings,
    *,
    logger: logging.Logger | None = None,
) -> AIRuntime:
    """Assemble a fully-wired :class:`AIRuntime` from settings.

    This is the single construction entry-point used by the app bootstrap.
    """
    _log = logger or logging.getLogger("aion.ai_runtime.factory")

    # 1. Model Registry
    registry = ModelRegistry()
    registry.register_from_settings(settings.models)

    # 2. Provider Manager
    provider_manager = ProviderManager()
    provider_manager.build_from_settings(settings)

    # 3. Resource Manager
    resource_manager = ResourceManager(settings=settings.resources)

    # 4. Model Lifecycle Manager
    lifecycle = ModelLifecycleManager(
        registry=registry,
        provider_manager=provider_manager,
        settings=settings.scheduler,
    )

    # 5. Model Scheduler
    scheduler = ModelScheduler(
        registry=registry,
        lifecycle=lifecycle,
        resources=resource_manager,
        settings=settings.scheduler,
    )

    # 6. Capability Router
    router = CapabilityRouter(scheduler=scheduler)

    # 7. Telemetry Manager
    telemetry = TelemetryManager(settings=settings.telemetry)

    # 8. Inference Manager
    inference_manager: Any = InferenceManager(
        router=router,
        scheduler=scheduler,
        provider_manager=provider_manager,
        telemetry=telemetry,
        settings=settings,
    )
    if settings.adaptive.enabled:
        from .adaptive import AdaptiveInferenceManager
        inference_manager = AdaptiveInferenceManager(
            base_inference_manager=inference_manager,
            settings=settings.adaptive,
        )

    # 9. Execution Queue (wraps inference_manager.infer)
    execution_queue = ExecutionQueue(
        settings=settings.scheduler,
        inference_fn=inference_manager.infer,
    )

    # 10. Health Monitor
    health_monitor = HealthMonitor(
        provider_manager=provider_manager,
        check_interval_seconds=60.0,
    )

    runtime = AIRuntime(
        settings=settings,
        registry=registry,
        provider_manager=provider_manager,
        resource_manager=resource_manager,
        lifecycle=lifecycle,
        scheduler=scheduler,
        router=router,
        inference_manager=inference_manager,
        execution_queue=execution_queue,
        telemetry=telemetry,
        health_monitor=health_monitor,
    )
    _log.info("AI Runtime assembled — %d model(s) in registry.", len(registry))
    return runtime
