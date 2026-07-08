"""Voice event helpers for the AION event bus."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from aion.core.event_bus import Event

from ..models import SpeechSynthesisResult, Transcript, VoiceTurnRequest, WakeWordMatch


class VoiceEventNames:
    """Canonical voice event names published on the event bus."""

    WAKE_WORD_DETECTED = "WakeWordDetected"
    SPEECH_STARTED = "SpeechStarted"
    SPEECH_ENDED = "SpeechEnded"
    TRANSCRIPT_READY = "TranscriptReady"
    TTS_STARTED = "TTSStarted"
    TTS_ENDED = "TTSEnded"
    VOICE_ERROR = "VoiceError"


def build_event(name: str, payload: Any, *, source: str = "voice") -> Event:
    """Create an event with a JSON-safe payload."""

    return Event(name=name, payload=_to_payload(payload), source=source)


def wake_word_detected(match: WakeWordMatch, *, source: str = "voice") -> Event:
    return build_event(VoiceEventNames.WAKE_WORD_DETECTED, match, source=source)


def speech_started(request: VoiceTurnRequest, *, source: str = "voice") -> Event:
    return build_event(VoiceEventNames.SPEECH_STARTED, request, source=source)


def speech_ended(request: VoiceTurnRequest, *, source: str = "voice") -> Event:
    return build_event(VoiceEventNames.SPEECH_ENDED, request, source=source)


def transcript_ready(transcript: Transcript, *, source: str = "voice") -> Event:
    return build_event(VoiceEventNames.TRANSCRIPT_READY, transcript, source=source)


def tts_started(request_text: str, *, source: str = "voice") -> Event:
    return build_event(VoiceEventNames.TTS_STARTED, {"text": request_text}, source=source)


def tts_ended(result: SpeechSynthesisResult, *, source: str = "voice") -> Event:
    return build_event(VoiceEventNames.TTS_ENDED, result, source=source)


def voice_error(error: Exception, *, source: str = "voice") -> Event:
    return build_event(
        VoiceEventNames.VOICE_ERROR,
        {"type": error.__class__.__name__, "message": str(error)},
        source=source,
    )


def _to_payload(payload: Any) -> dict[str, Any]:
    if is_dataclass(payload):
        return asdict(payload)
    if isinstance(payload, dict):
        return dict(payload)
    return {"value": payload}