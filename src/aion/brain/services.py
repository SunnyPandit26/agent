"""Brain orchestration services for AION."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from ..config.settings import RuntimeSettings
from ..core.event_bus import EventBus
from ..execution.models import ExecutionTask
from ..execution.pipeline import ExecutionPipeline
from ..memory.store import JsonMemoryStore
from ..planner.planner import Plan, PlanStep, RuleBasedPlanner
from .context import ContextBuilder
from .events import brain_error, context_built, intent_analyzed, memory_retrieved, memory_updated, plan_created, reasoned, request_received, response_generated, task_selected
from .llm import LLMProvider, RuleBasedLLMProvider
from .memory import BrainMemoryRepository
from .models import BrainRequest, BrainResponse, BrainSource, BrainDecision, IntentResult
from .reasoning import ReasoningEngine, build_brain_response
from .state import BrainStateStore


class BrainError(RuntimeError):
    """Base error for brain orchestration failures."""


class BrainBusyError(BrainError):
    """Raised when the brain is already processing a request."""


class BrainTimeoutError(BrainError):
    """Raised when the brain pipeline exceeds its configured timeout."""


@dataclass(slots=True)
class IntentAnalyzer:
    """Deterministic intent analyzer used until a richer model is configured."""

    def analyze(self, request: BrainRequest) -> IntentResult:
        text = request.text.lower().strip()
        if any(token in text for token in ("open", "launch", "start")):
            return IntentResult(intent="launch_task", confidence=0.91, agent=self._agent_for(request.source), required_capabilities=("filesystem", "browser"))
        if any(token in text for token in ("write", "code", "generate", "build")):
            return IntentResult(intent="coding_request", confidence=0.9, agent="coding", required_capabilities=("filesystem", "editor", "terminal"))
        if any(token in text for token in ("search", "find", "look up")):
            return IntentResult(intent="search_request", confidence=0.84, agent="browser", required_capabilities=("browser",))
        if any(token in text for token in ("stop", "cancel", "abort")):
            return IntentResult(intent="cancel_request", confidence=0.95, agent=self._agent_for(request.source), required_capabilities=(), is_actionable=False)
        return IntentResult(intent="general_assistance", confidence=0.72, agent=self._agent_for(request.source), required_capabilities=())

    def _agent_for(self, source: BrainSource) -> str:
        mapping = {
            BrainSource.VOICE: "voice",
            BrainSource.VISION: "vision",
            BrainSource.GESTURE: "gesture",
            BrainSource.BROWSER: "browser",
            BrainSource.CODING: "coding",
            BrainSource.AUTOMATION: "automation",
            BrainSource.FILE_MANAGER: "file_manager",
            BrainSource.DESKTOP_CONTROLLER: "desktop_controller",
            BrainSource.SYSTEM: "brain",
        }
        return mapping.get(source, "brain")


@dataclass(slots=True)
class BrainService:
    """Central orchestration brain for all AION requests."""

    settings: RuntimeSettings
    event_bus: EventBus
    planner: RuleBasedPlanner
    memory_store: JsonMemoryStore | None
    llm_provider: LLMProvider | None = None
    execution_pipeline: ExecutionPipeline | None = None
    logger: logging.Logger | None = None
    state_store: BrainStateStore = field(default_factory=BrainStateStore)
    _logger: logging.Logger = field(init=False, repr=False)
    _intent_analyzer: IntentAnalyzer = field(init=False, repr=False)
    _memory_repository: BrainMemoryRepository = field(init=False, repr=False)
    _context_builder: ContextBuilder = field(init=False, repr=False)
    _reasoning_engine: ReasoningEngine = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._logger = self.logger or logging.getLogger(__name__)
        self._intent_analyzer = IntentAnalyzer()
        self._memory_repository = BrainMemoryRepository(self.memory_store)
        self._context_builder = ContextBuilder(self.settings, self.memory_store)
        self._reasoning_engine = ReasoningEngine(self.settings, self.llm_provider or RuleBasedLLMProvider())

    async def process_request(self, request: BrainRequest) -> BrainResponse:
        try:
            if self.settings.voice.session.timeout_seconds > 0:
                return await asyncio.wait_for(self._process_request(request), self.settings.voice.session.timeout_seconds)
            return await self._process_request(request)
        except asyncio.TimeoutError as exc:
            error = BrainTimeoutError("Brain request timed out.")
            await self._publish(brain_error(error))
            self._logger.exception("Brain pipeline timed out")
            raise error from exc
        except Exception as exc:
            await self._publish(brain_error(exc))
            self._logger.exception("Brain pipeline failed")
            raise

    async def _process_request(self, request: BrainRequest) -> BrainResponse:
        await self.state_store.enter(request)
        await self._publish(request_received(request))

        intent = self._intent_analyzer.analyze(request)
        await self._publish(intent_analyzed(intent))

        memory_hits = self._memory_repository.retrieve(request)
        await self._publish(memory_retrieved({"count": len(memory_hits), "request_id": str(request.request_id)}))

        context = self._context_builder.build(request, intent, memory_hits)
        await self._publish(context_built(context))

        plan = self._build_plan(request, intent, context)
        await self._publish(plan_created(plan))

        decision, reasoning, token_usage, streamed = await self._reasoning_engine.reason(context)
        await self._publish(reasoned(decision))
        await self._publish(task_selected(decision))

        # ----------------------------------------------------------------
        # Agent Execution — dispatch task to the selected agent executor
        # ----------------------------------------------------------------
        decision = await self._execute_agent(request, intent, decision)

        response = build_brain_response(context, decision, reasoning, token_usage, streamed)
        await self._publish(response_generated(response))

        updates = self._memory_repository.store_turn(request, response)
        await self._publish(memory_updated({"count": len(updates), "request_id": str(request.request_id)}))
        await self.state_store.leave(entry=response_to_state_entry(response))

        self._logger.info(
            "Brain processed request_id=%s source=%s intent=%s agent=%s",
            request.request_id,
            request.source.value,
            intent.intent,
            decision.selected_agent.agent,
        )
        return response

    async def _execute_agent(
        self,
        request: BrainRequest,
        intent: IntentResult,
        decision: BrainDecision,
    ) -> BrainDecision:
        """Dispatch the task to the execution pipeline and fold results back.

        If no execution pipeline is configured (e.g. in tests that only care
        about the planning stage) the original decision is returned unchanged.
        """
        if self.execution_pipeline is None:
            return decision

        agent = decision.selected_agent.agent
        exec_task = ExecutionTask(
            description=decision.tasks[0].description if decision.tasks else request.text,
            agent=agent,
            intent=intent.intent,
            raw_request=request.text,
            conversation_id=request.conversation_id,
            metadata=dict(request.metadata),
            allow_long_running=request.allow_long_running,
            retryable=decision.tasks[0].retryable if decision.tasks else True,
        )

        exec_result = await self.execution_pipeline.run(
            exec_task,
            required_capabilities=frozenset(intent.required_capabilities),
        )

        self._logger.info(
            "Execution agent=%s status=%s duration_ms=%.1f retries=%d",
            agent,
            exec_result.status.value,
            exec_result.duration_ms,
            exec_result.retries_used,
        )

        # Fold execution output into the response text so the user
        # sees real results, not the planning placeholder.
        return BrainDecision(
            selected_agent=decision.selected_agent,
            tasks=decision.tasks,
            response_text=_format_execution_response(
                exec_result.output, exec_result.status.value
            ),
            confidence=decision.confidence,
            can_resume=decision.can_resume,
        )

    def _build_plan(self, request: BrainRequest, intent: IntentResult, context: object) -> Plan:
        goal = request.response_hint or request.text.strip()
        plan = self.planner.create_plan(goal)
        if intent.intent == "launch_task" and plan.steps:
            return plan
        return Plan(goal=goal, steps=plan.steps or (PlanStep(description=f"Handle {goal}"),))

    async def _publish(self, event) -> None:
        await self.event_bus.publish(event)


def _format_execution_response(output: str, status: str) -> str:
    """Convert an execution result into a clean user-facing message."""
    if status == "success":
        return output
    if status == "not_implemented":
        return f"⚠ {output}"
    if status == "timeout":
        return f"⏱ {output}"
    if status == "cancelled":
        return f"🚫 {output}"
    if status == "permission_denied":
        return f"🔒 {output}"
    # failed
    return f"❌ {output}"


def response_to_state_entry(response: BrainResponse):
    from .models import BrainStateEntry

    return BrainStateEntry(
        conversation_id=response.conversation_id,
        request_id=response.request_id,
        text=response.context.request.text,
        response_text=response.decision.response_text,
        intent=response.intent.intent,
    )
