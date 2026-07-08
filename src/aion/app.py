"""Application bootstrap for AION."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from .ai_runtime.manager import AIRuntime, build_runtime
from .config.settings import RuntimeSettings, load_settings
from .core.container import ServiceContainer
from .core.event_bus import EventBus
from .core.module import LifecycleModule
from .core.registry import ModuleRegistry
from .execution.agents import (
    AutomationAgentExecutor,
    BrainAgentExecutor,
    BrowserAgentExecutor,
    CodingAgentExecutor,
    DesktopControllerAgentExecutor,
    FileManagerAgentExecutor,
    GestureAgentExecutor,
    MemoryAgentExecutor,
    VisionAgentExecutor,
    VoiceAgentExecutor,
)
from .execution.pipeline import ExecutionPipeline
from .execution.registry import ExecutorRegistry
from .logging.setup import configure_logging
from .memory.store import JsonMemoryStore
from .planner.planner import RuleBasedPlanner


@dataclass(slots=True)
class AionApp:
    """Coordinates the runtime services for the AION operating layer."""

    settings: RuntimeSettings = field(default_factory=RuntimeSettings)
    modules: ModuleRegistry = field(default_factory=ModuleRegistry)
    memory_store: JsonMemoryStore | None = None
    planner: RuleBasedPlanner = field(default_factory=RuleBasedPlanner)
    event_bus: EventBus = field(default_factory=EventBus)
    container: ServiceContainer = field(default_factory=ServiceContainer)
    ai_runtime: AIRuntime | None = None

    @classmethod
    def bootstrap(cls, config_path: Path | None = None) -> "AionApp":
        """Build an app instance from persisted configuration."""

        settings = load_settings(config_path)
        configure_logging(settings.log_level)
        memory_store = JsonMemoryStore(settings.data_dir / "memory.json")
        planner = RuleBasedPlanner()
        event_bus = EventBus()
        container = ServiceContainer(event_bus=event_bus)

        # Register core singletons in the dependency injection container
        container.register_instance(RuntimeSettings, settings)
        container.register_instance(JsonMemoryStore, memory_store)
        container.register_instance(RuleBasedPlanner, planner)

        app = cls(
            settings=settings,
            memory_store=memory_store,
            planner=planner,
            event_bus=event_bus,
            container=container,
        )

        # Build AI Runtime (provider-agnostic model layer)
        if settings.ai_runtime.enabled:
            runtime = build_runtime(settings.ai_runtime)
            app.ai_runtime = runtime
            container.register_instance(AIRuntime, runtime)

        # Import module factories
        from .brain.module import build_brain_module
        from .gesture.module import build_gesture_module
        from .vision.module import build_vision_module
        from .voice.module import build_voice_module

        # Build vision & gesture modules first — their engines are needed by executors
        vision_mod = build_vision_module(
            event_bus=event_bus,
            settings=settings.vision,
        )
        app.register_module(vision_mod)
        container.register_instance(vision_mod.__class__, vision_mod)

        gesture_mod = build_gesture_module(
            event_bus=event_bus,
            settings=settings.gesture,
        )
        app.register_module(gesture_mod)
        container.register_instance(gesture_mod.__class__, gesture_mod)

        # Build OSCL Module
        from .oscl.module import build_oscl_module
        tool_mgr = app.ai_runtime.tool_manager if app.ai_runtime else None
        oscl_mod = build_oscl_module(
            settings=settings,
            event_bus=event_bus,
            tool_manager=tool_mgr,
            ai_runtime=app.ai_runtime,
        )
        app.register_module(oscl_mod)
        container.register_instance(oscl_mod.__class__, oscl_mod)

        # Build UI Automation Module
        from .ui.module import build_ui_module
        ui_mod = build_ui_module(
            settings=settings,
            event_bus=event_bus,
            os_manager=oscl_mod.manager,
            tool_manager=tool_mgr,
            ai_runtime=app.ai_runtime,
        )
        app.register_module(ui_mod)
        container.register_instance(ui_mod.__class__, ui_mod)

        # Build Agent Module
        from .agent.module import build_agent_module
        agent_mod = build_agent_module(
            settings=settings,
            event_bus=event_bus,
            logger=logging.getLogger("aion.agent"),
        )
        app.register_module(agent_mod)
        container.register_instance(agent_mod.__class__, agent_mod)

        # Build execution registry & pipeline
        exec_registry = ExecutorRegistry()
        exec_pipeline = ExecutionPipeline(registry=exec_registry)

        # Register executors that have real implementations
        exec_pipeline.register_executor(BrainAgentExecutor())
        exec_pipeline.register_executor(VoiceAgentExecutor())
        exec_pipeline.register_executor(
            MemoryAgentExecutor(memory_store),
            capabilities=frozenset({"store", "retrieve", "search", "update"}),
        )
        exec_pipeline.register_executor(
            VisionAgentExecutor(vision_mod.engine),
            capabilities=frozenset({"camera", "object_detection", "face_detection"}),
        )
        exec_pipeline.register_executor(
            GestureAgentExecutor(gesture_mod.engine),
            capabilities=frozenset({"gesture_recognition", "hand_tracking"}),
        )
        # Unavailable agents — return structured NOT_IMPLEMENTED results
        exec_pipeline.register_executor(CodingAgentExecutor())
        exec_pipeline.register_executor(BrowserAgentExecutor())
        exec_pipeline.register_executor(AutomationAgentExecutor())
        exec_pipeline.register_executor(FileManagerAgentExecutor())
        exec_pipeline.register_executor(DesktopControllerAgentExecutor())

        # Brain module — inject execution pipeline so decisions are actually dispatched
        brain_mod = build_brain_module(
            settings=settings,
            event_bus=event_bus,
            planner=planner,
            memory_store=memory_store,
            execution_pipeline=exec_pipeline,
        )
        app.register_module(brain_mod)
        container.register_instance(brain_mod.__class__, brain_mod)

        voice_mod = build_voice_module(
            settings=settings,
            event_bus=event_bus,
            planner=planner,
            memory_store=memory_store,
            brain_service=brain_mod.service,
        )
        app.register_module(voice_mod)
        container.register_instance(voice_mod.__class__, voice_mod)

        return app

    def register_module(self, module: LifecycleModule) -> None:
        """Register a lifecycle-aware module with the runtime."""

        self.modules.register(module)

    def start(self) -> None:
        """Start all registered modules (synchronous portion)."""

        for module in self.modules.values():
            module.start()

    async def start_async(self) -> None:
        """Start async services (AI Runtime background workers)."""

        if self.ai_runtime is not None:
            await self.ai_runtime.start()

    def stop(self) -> None:
        """Stop all registered modules in reverse order."""

        for module in reversed(list(self.modules.values())):
            module.stop()

    async def stop_async(self) -> None:
        """Stop async services gracefully."""

        if self.ai_runtime is not None:
            await self.ai_runtime.stop()
