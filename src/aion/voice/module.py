"""Voice module factory for AION."""

from __future__ import annotations

import logging

from ..brain import BrainService
from ..config.settings import RuntimeSettings
from ..core.event_bus import EventBus
from ..memory.store import JsonMemoryStore
from ..planner.planner import RuleBasedPlanner
from .controller import VoiceController, VoiceModule
from .engines import NoiseSuppressor, SpeechRecognizer, SpeechSynthesizer, WakeWordDetector
from .providers import AdaptiveNoiseSuppressor, KeywordWakeWordDetector, OfflineSpeechRecognizer, QueuedSpeechSynthesizer
from .services import VoiceEngine


def build_voice_module(
    *,
    settings: RuntimeSettings,
    event_bus: EventBus,
    planner: RuleBasedPlanner,
    memory_store: JsonMemoryStore | None,
    brain_service: BrainService | None = None,
    wake_word_detector: WakeWordDetector | None = None,
    speech_recognizer: SpeechRecognizer | None = None,
    speech_synthesizer: SpeechSynthesizer | None = None,
    noise_suppressor: NoiseSuppressor | None = None,
    logger: logging.Logger | None = None,
) -> VoiceModule:
    """Build the default production voice module with injectable providers."""

    resolved_brain_service = brain_service or BrainService(
        settings=settings,
        event_bus=event_bus,
        planner=planner,
        memory_store=memory_store,
        logger=logger,
    )

    engine = VoiceEngine(
        settings=settings,
        event_bus=event_bus,
        brain_service=resolved_brain_service,
        wake_word_detector=wake_word_detector or KeywordWakeWordDetector(),
        speech_recognizer=speech_recognizer or OfflineSpeechRecognizer(),
        speech_synthesizer=speech_synthesizer or QueuedSpeechSynthesizer(),
        noise_suppressor=noise_suppressor or AdaptiveNoiseSuppressor(),
        logger=logger,
    )
    return VoiceModule(controller=VoiceController(engine=engine))