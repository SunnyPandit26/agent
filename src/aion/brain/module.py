"""Brain module factory for AION."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..config.settings import RuntimeSettings
from ..core.event_bus import EventBus
from ..core.module import LifecycleModule, ModuleInfo
from ..execution.pipeline import ExecutionPipeline
from ..memory.store import JsonMemoryStore
from ..planner.planner import RuleBasedPlanner
from .llm import LLMProvider
from .services import BrainService


@dataclass(slots=True)
class BrainModule(LifecycleModule):
    """Lifecycle wrapper for the cognitive brain."""

    service: BrainService
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(name="brain", version="0.1.0", description="AION cognitive brain")
    )
    _running: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def status(self) -> str:
        return "running" if self._running else "stopped"


def build_brain_module(
    *,
    settings: RuntimeSettings,
    event_bus: EventBus,
    planner: RuleBasedPlanner,
    memory_store: JsonMemoryStore | None,
    llm_provider: LLMProvider | None = None,
    execution_pipeline: ExecutionPipeline | None = None,
    logger: logging.Logger | None = None,
) -> BrainModule:
    service = BrainService(
        settings=settings,
        event_bus=event_bus,
        planner=planner,
        memory_store=memory_store,
        llm_provider=llm_provider,
        execution_pipeline=execution_pipeline,
        logger=logger,
    )
    return BrainModule(service=service)
