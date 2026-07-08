"""Response generator layer for AION Brain."""

from __future__ import annotations

import os
from dataclasses import dataclass
from ..config.settings import RuntimeSettings
from .models import BrainDecision, ContextSnapshot


class ResponseGenerator:
    """Generates user-facing conversational responses based on intent and plans."""

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings

    def generate_response(
        self,
        context: ContextSnapshot,
        decision: BrainDecision,
        clarification: str | None = None
    ) -> str:
        """Formulate the final response string, keeping debug details hidden unless requested."""
        if clarification:
            return clarification

        # Check if debug mode is active
        debug_mode = (
            os.environ.get("AION_DEBUG") == "true" or 
            self.settings.feature_flags.get("debug", False)
        )

        intent = context.intent.intent
        raw_text = context.request.text.strip()

        # If a custom response hint or text is present, format it conversationally
        if (
            decision.response_text and 
            not decision.response_text.startswith("I understood") and 
            not decision.response_text.startswith("Analyze intent=")
        ):
            user_msg = decision.response_text
        else:
            # Map intents to natural professional responses
            if intent == "launch_task":
                user_msg = f"I am preparing the workspace to launch the requested task: '{raw_text}'."
            elif intent == "coding_request":
                user_msg = f"I have processed your request for writing code. Let me generate the solution for you."
            elif intent == "search_request":
                user_msg = f"I am initiating a web search to find relevant information on: '{raw_text}'."
            elif intent == "cancel_request":
                user_msg = "Understood. Cancelling the current active command and restoring idle state."
            else:
                user_msg = f"I've processed your request: '{raw_text}'. Let me help you with that."

        # Expose internal planning details ONLY in debug mode
        if debug_mode:
            steps_str = ", ".join(t.description for t in decision.tasks)
            debug_info = f"\n[DEBUG - Intent: {intent}, Agent: {decision.selected_agent.agent}, Plan Steps: [{steps_str}]]"
            return user_msg + debug_info

        return user_msg
