"""Reasoning engine for the AION brain."""

from __future__ import annotations

from dataclasses import dataclass

from ..config.settings import RuntimeSettings
from ..planner.planner import Plan, PlanStep
from .llm import LLMMessage, LLMProvider
from .models import BrainAgentSelection, BrainDecision, BrainReasoningTrace, BrainResponse, BrainTask, ContextSnapshot, IntentResult


@dataclass(slots=True)
class ReasoningEngine:
    """Converts context into a response using conversational managers and an optional LLM provider."""

    settings: RuntimeSettings
    llm_provider: LLMProvider | None = None

    async def reason(self, context: ContextSnapshot) -> tuple[BrainDecision, BrainReasoningTrace, int, bool]:
        # Import conversational managers
        from .conversation import ConversationManager, ContextManager
        from .response_generator import ResponseGenerator

        conv_mgr = ConversationManager(self.settings)
        ctx_mgr = ContextManager(self.settings)
        resp_gen = ResponseGenerator(self.settings)

        # 1. Check for Greetings
        greeting = conv_mgr.check_greeting(context.request.text)
        if greeting:
            decision = BrainDecision(
                selected_agent=BrainAgentSelection(agent="brain", reason="greeting"),
                tasks=(),
                response_text=greeting,
                confidence=1.0,
                can_resume=True,
            )
            reasoning = BrainReasoningTrace(
                steps=("greeting_detected",),
                reflection="Politely greeted the user.",
                verification="conversational_reply",
            )
            return decision, reasoning, 0, False

        # 2. Check for Small Talk
        small_talk = conv_mgr.check_small_talk(context.request.text)
        if small_talk:
            decision = BrainDecision(
                selected_agent=BrainAgentSelection(agent="brain", reason="small_talk"),
                tasks=(),
                response_text=small_talk,
                confidence=1.0,
                can_resume=True,
            )
            reasoning = BrainReasoningTrace(
                steps=("small_talk_detected",),
                reflection="Engaged in polite small talk.",
                verification="conversational_reply",
            )
            return decision, reasoning, 0, False

        # 3. Check for Ambiguity & Clarification
        clarification = ctx_mgr.is_ambiguous(context.request.text, context.intent)
        if clarification:
            decision = BrainDecision(
                selected_agent=BrainAgentSelection(agent="brain", reason="clarification_needed"),
                tasks=(),
                response_text=clarification,
                confidence=1.0,
                can_resume=True,
            )
            reasoning = BrainReasoningTrace(
                steps=("clarification_triggered",),
                reflection="Request was too short or ambiguous.",
                verification="user_prompt_requested",
            )
            return decision, reasoning, 0, False

        # 4. Standard task/query reasoning
        prompt = self._build_prompt(context)
        if self.llm_provider is None:
            response = self._rule_based_response(context)
            usage = len(prompt.split()) + len(response.split())
            streamed = False
        else:
            llm_response = await self.llm_provider.complete(
                [LLMMessage(role="system", content="You are AION Brain."), LLMMessage(role="user", content=prompt)],
                temperature=self.settings.voice.text_to_speech.speed / 10 if hasattr(self.settings, "voice") else 0.2,
                timeout_seconds=self._brain_timeout_seconds(),
            )
            response = llm_response.text.strip() or self._rule_based_response(context)
            usage = llm_response.usage.total_tokens
            streamed = llm_response.finish_reason != "stop"

        # Determine the selected agent based on the intent (e.g. coding, browser, voice, etc.)
        # Brain only orchestrates: it selects the dedicated agent to process the tasks
        agent_selection = self._select_agent(context.intent)

        decision = BrainDecision(
            selected_agent=agent_selection,
            tasks=self._build_tasks(context),
            response_text=response,
            confidence=max(context.intent.confidence, 0.5),
            can_resume=not context.request.allow_long_running,
        )

        # Generate a professional, natural language user-facing response (hides debug unless active)
        user_facing_response = resp_gen.generate_response(context, decision)
        decision = BrainDecision(
            selected_agent=decision.selected_agent,
            tasks=decision.tasks,
            response_text=user_facing_response,
            confidence=decision.confidence,
            can_resume=decision.can_resume,
        )

        reasoning = BrainReasoningTrace(
            steps=(
                f"intent={context.intent.intent}",
                f"agent={decision.selected_agent.agent}",
                f"tasks={len(decision.tasks)}",
            ),
            reflection=self._build_reflection(context),
            verification="action_verified" if decision.tasks else "no_action_required",
        )
        return decision, reasoning, usage, streamed

    def _build_prompt(self, context: ContextSnapshot) -> str:
        return (
            f"Analyze intent={context.intent.intent}; source={context.request.source.value}; "
            f"request={context.request.text}; context={context.summary};"
        )

    def _rule_based_response(self, context: ContextSnapshot) -> str:
        if context.request.response_hint:
            return context.request.response_hint
        return f"I understood the request to '{context.request.text}'. Executing the planned steps."

    def _select_agent(self, intent: IntentResult) -> BrainAgentSelection:
        return BrainAgentSelection(agent=intent.agent, reason=f"intent={intent.intent}")

    def _build_tasks(self, context: ContextSnapshot) -> tuple[BrainTask, ...]:
        plan = context.intent.intent.replace("_", " ")
        subtasks = context.request.metadata.get("subtasks", [])
        if subtasks:
            return tuple(
                BrainTask(description=step.description, order=index, agent=context.intent.agent)
                for index, step in enumerate(subtasks, start=1)
            )
        return (BrainTask(description=f"Handle {plan}", order=1, agent=context.intent.agent),)

    def _build_reflection(self, context: ContextSnapshot) -> str:
        return f"Checked {len(context.memory_hits)} memories and selected {context.intent.agent}."

    def _brain_timeout_seconds(self) -> float:
        voice_timeout = getattr(self.settings.voice.session, "timeout_seconds", 30.0)
        return max(1.0, min(voice_timeout, 30.0))


def build_brain_response(
    request: ContextSnapshot,
    decision: BrainDecision,
    reasoning: BrainReasoningTrace,
    token_usage: int,
    streamed: bool,
) -> BrainResponse:
    plan = Plan(goal=request.request.text, steps=tuple(PlanStep(description=task.description) for task in decision.tasks))
    return BrainResponse(
        request_id=request.request.request_id,
        conversation_id=request.request.conversation_id,
        intent=request.intent,
        context=request,
        plan=plan,
        decision=decision,
        reasoning=reasoning,
        token_usage=token_usage,
        streamed=streamed,
    )
