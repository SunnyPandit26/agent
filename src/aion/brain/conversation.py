"""Conversation and Context Management for AION Brain."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..config.settings import RuntimeSettings
from .models import BrainRequest, IntentResult


class ConversationManager:
    """Manages conversational dialogue states, greetings, and small talk."""

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings

    def check_greeting(self, text: str) -> str | None:
        """Identify greetings and return a natural professional response."""
        normalized = text.lower().strip()
        greetings = {
            r"\b(hello|hi|hey|greetings|hola|howdy)\b": "Hello! I am AION, your AI operating assistant. How can I help you today?",
            r"\b(good morning)\b": "Good morning! How can I assist you with your system tasks today?",
            r"\b(good afternoon)\b": "Good afternoon! What can I help you with today?",
            r"\b(good evening)\b": "Good evening! I am here and ready to assist you.",
        }
        for pattern, response in greetings.items():
            if re.search(pattern, normalized):
                return response
        return None

    def check_small_talk(self, text: str) -> str | None:
        """Identify small talk and return a polite, professional reply."""
        normalized = text.lower().strip()
        small_talk = {
            r"\b(how are you|how's it going|how do you do)\b": 
                "I am running smoothly and all system components are fully operational. Thank you for asking! How can I assist you today?",
            r"\b(who are you|what is your name)\b": 
                "I am AION (Artificial Intelligence Operating Network), your specialized Windows companion. I can help control your system, write code, browse the web, or track hand gestures.",
            r"\b(what can you do|what are your capabilities)\b": 
                "I can coordinate system operations, generate code, perform web searches, track hand gestures, and recognize wake words to execute tasks locally on your machine.",
            r"\b(thank you|thanks)\b": 
                "You're very welcome! Let me know if there's anything else I can do for you.",
        }
        for pattern, response in small_talk.items():
            if re.search(pattern, normalized):
                return response
        return None


class ContextManager:
    """Tracks session context, ambiguous intents, and handles follow-up queries."""

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings

    def is_ambiguous(self, text: str, intent: IntentResult) -> str | None:
        """Determine if a request is too ambiguous and needs clarification.
        
        Returns a clarification question if ambiguous, otherwise None.
        """
        words = text.split()
        if len(words) == 0:
            return "It looks like you didn't enter anything. How can I help you?"
            
        if len(words) == 1:
            word = words[0].lower().strip()
            if word in ("open", "launch", "start", "run"):
                return "Which application or task would you like me to launch?"
            if word in ("search", "find", "google", "look"):
                return "What topic or term would you like me to search for?"
            if word in ("code", "write", "generate"):
                return "What program or logic would you like me to write code for?"
                
        # If the intent is classified as actionable but lacks any specific target detail
        if intent.intent == "launch_task" and len(words) < 2:
            return "Could you specify which application you want me to launch?"
        if intent.intent == "search_request" and len(words) < 2:
            return "Could you provide more details about what you would like to search?"
            
        return None

    def is_follow_up(self, text: str, history: list[str]) -> bool:
        """Detect if the current request is a follow-up to previous messages."""
        if not history:
            return False
        normalized = text.lower().strip()
        follow_up_triggers = (
            "explain", "explain it", "show more", "run that", "why", 
            "what does that mean", "tell me more", "elaborate", "can you explain"
        )
        return any(normalized.startswith(trigger) for trigger in follow_up_triggers)
