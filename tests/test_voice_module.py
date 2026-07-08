"""Tests for the AION voice engine."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from aion.config.settings import NoiseSettings, RuntimeSettings, VoiceSettings, WakeWordSettings
from aion.core.event_bus import EventBus
from aion.memory.store import JsonMemoryStore
from aion.planner.planner import RuleBasedPlanner
from aion.brain import BrainRequest
from aion.voice import AudioSample, VoiceEventNames, VoiceTurnRequest, build_voice_module
from aion.voice.services import SpeechOutputQueue, VoiceBusyError, VoiceInterruptedError, VoiceSessionManager
from aion.voice.models import SpeechSynthesisRequest, SpeechSynthesisResult


def test_voice_engine_persists_transcripts_and_publishes_events(tmp_path) -> None:
    """A full voice turn should detect wake words, store memory, and emit bus events."""

    async def scenario() -> tuple[list[str], object]:
        bus = EventBus()
        memory_store = JsonMemoryStore(tmp_path / "memory.json")
        observed: list[str] = []

        def capture(event) -> None:
            observed.append(event.name)

        bus.subscribe(capture)
        settings = RuntimeSettings(
            voice=VoiceSettings(
                wake_words=WakeWordSettings(phrases=("hey aion",), require_exact_match=True),
                noise=NoiseSettings(enabled=False),
            )
        )
        module = build_voice_module(
            settings=settings,
            event_bus=bus,
            planner=RuleBasedPlanner(),
            memory_store=memory_store,
        )

        result = await module.controller.handle_turn(
            VoiceTurnRequest(
                samples=(
                    AudioSample(text="Hey AION", energy=0.1),
                    AudioSample(text="open the browser", energy=0.2),
                ),
                response_text="Opening the browser.",
            )
        )
        await bus.drain()
        await module.controller.shutdown()
        await bus.shutdown()
        return observed, result

    observed, result = asyncio.run(scenario())

    assert result.ignored is False
    assert result.transcript is not None
    assert result.transcript.text == "open the browser."
    assert result.plan is not None
    assert result.plan.goal == "open the browser."
    assert VoiceEventNames.WAKE_WORD_DETECTED in observed
    assert VoiceEventNames.TRANSCRIPT_READY in observed
    assert VoiceEventNames.TTS_STARTED in observed
    assert VoiceEventNames.TTS_ENDED in observed


def test_voice_engine_ignores_random_speech_without_wake_word(tmp_path) -> None:
    """Speech without a configured wake word should be ignored."""

    async def scenario() -> object:
        bus = EventBus()
        memory_store = JsonMemoryStore(tmp_path / "memory.json")
        module = build_voice_module(
            settings=RuntimeSettings(),
            event_bus=bus,
            planner=RuleBasedPlanner(),
            memory_store=memory_store,
        )

        result = await module.controller.handle_turn(
            VoiceTurnRequest(samples=(AudioSample(text="what time is it", energy=0.2),))
        )
        await module.controller.shutdown()
        await bus.shutdown()
        return result, memory_store.list()

    result, entries = asyncio.run(scenario())

    assert result.ignored is True
    assert result.transcript is None
    assert entries == []


def test_voice_engine_calls_injected_brain_service(tmp_path) -> None:
    """Voice should hand the transcribed request off to the injected brain service."""

    class FakeBrainService:
        def __init__(self) -> None:
            self.requests: list[BrainRequest] = []

        async def process_request(self, request: BrainRequest):
            self.requests.append(request)
            return SimpleNamespace(
                decision=SimpleNamespace(response_text="Brain accepted the task."),
                plan=SimpleNamespace(goal="brain-handled-goal"),
            )

    async def scenario() -> tuple[object, list[BrainRequest]]:
        bus = EventBus()
        memory_store = JsonMemoryStore(tmp_path / "memory.json")
        fake_brain = FakeBrainService()
        module = build_voice_module(
            settings=RuntimeSettings(
                voice=VoiceSettings(
                    wake_words=WakeWordSettings(phrases=("hey aion",), require_exact_match=True),
                    noise=NoiseSettings(enabled=False),
                )
            ),
            event_bus=bus,
            planner=RuleBasedPlanner(),
            memory_store=memory_store,
            brain_service=fake_brain,  # type: ignore[arg-type]
        )

        result = await module.controller.handle_turn(
            VoiceTurnRequest(samples=(AudioSample(text="Hey AION open settings", energy=0.2),))
        )
        await module.controller.shutdown()
        await bus.shutdown()
        return result, fake_brain.requests

    result, requests = asyncio.run(scenario())

    assert len(requests) == 1
    assert requests[0].text == "open settings."
    assert result.plan.goal == "brain-handled-goal"
    assert result.speech is not None


def test_voice_session_manager_rejects_overlapping_sessions() -> None:
    """The session manager should prevent concurrent turns by default."""

    async def scenario() -> None:
        manager = VoiceSessionManager()
        async with manager.session(uuid4(), allow_overlap=False):
            with pytest.raises(VoiceBusyError):
                async with manager.session(uuid4(), allow_overlap=False):
                    pass

    asyncio.run(scenario())


def test_speech_output_queue_can_interrupt_active_speech() -> None:
    """Queued speech should be cancellable while in progress."""

    class InterruptibleSynthesizer:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def synthesize(
            self,
            request: SpeechSynthesisRequest,
            settings,
        ) -> SpeechSynthesisResult:
            self.started.set()
            await self.release.wait()
            return SpeechSynthesisResult(
                request_id=uuid4(),
                voice=settings.voice,
                text=request.text,
                duration_seconds=0.5,
            )

    async def scenario() -> bool:
        synthesizer = InterruptibleSynthesizer()
        queue = SpeechOutputQueue(synthesizer)
        task = asyncio.create_task(
            queue.speak(
                SpeechSynthesisRequest(text="hello world"),
                settings=RuntimeSettings().voice.text_to_speech,
            )
        )
        await synthesizer.started.wait()
        interrupted = await queue.interrupt()
        synthesizer.release.set()
        with pytest.raises(VoiceInterruptedError):
            await task
        await queue.shutdown()
        return interrupted

    assert asyncio.run(scenario()) is True