"""LLM provider abstractions for AION brain reasoning."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """One message exchanged with an LLM provider."""

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class LLMUsage:
    """Token accounting for a provider call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """A completed provider response."""

    text: str
    usage: LLMUsage = LLMUsage()
    finish_reason: str = "stop"


class LLMProvider(Protocol):
    """Provider abstraction for future LLM integrations."""

    async def complete(self, messages: Sequence[LLMMessage], *, temperature: float = 0.2, timeout_seconds: float = 30.0) -> LLMResponse:
        raise NotImplementedError

    async def stream(self, messages: Sequence[LLMMessage], *, temperature: float = 0.2, timeout_seconds: float = 30.0) -> AsyncIterator[str]:
        raise NotImplementedError


class RuleBasedLLMProvider:
    """Deterministic provider used until a real LLM is configured."""

    async def complete(self, messages: Sequence[LLMMessage], *, temperature: float = 0.2, timeout_seconds: float = 30.0) -> LLMResponse:
        text = messages[-1].content if messages else ""
        token_estimate = sum(max(len(message.content.split()), 1) for message in messages)
        return LLMResponse(text=text, usage=LLMUsage(prompt_tokens=token_estimate, completion_tokens=max(len(text.split()), 1)))

    async def stream(self, messages: Sequence[LLMMessage], *, temperature: float = 0.2, timeout_seconds: float = 30.0) -> AsyncIterator[str]:
        response = await self.complete(messages, temperature=temperature, timeout_seconds=timeout_seconds)
        for word in response.text.split():
            yield word
