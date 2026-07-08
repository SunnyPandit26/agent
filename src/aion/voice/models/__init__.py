"""Voice domain models for AION."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID, uuid4

from ...planner.planner import Plan


@dataclass(frozen=True, slots=True)
class AudioSample:
    """Represents a small chunk of input from the microphone stream."""

    text: str | None = None
    audio: bytes | None = None
    energy: float = 0.0
    silence: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True, slots=True)
class WakeWordMatch:
    """Represents a successful wake-word detection."""

    phrase: str
    confidence: float
    source_text: str


@dataclass(frozen=True, slots=True)
class TranscriptChunk:
    """Streaming intermediate transcription result."""

    text: str
    confidence: float
    language: str
    is_final: bool = False


@dataclass(frozen=True, slots=True)
class Transcript:
    """Final transcription result."""

    text: str
    confidence: float
    language: str
    punctuation_applied: bool = False
    detected_language: str | None = None


@dataclass(frozen=True, slots=True)
class NoiseProfile:
    """Noise calibration summary."""

    average_energy: float
    silence_threshold: float
    suppression_level: float


@dataclass(frozen=True, slots=True)
class SpeechSynthesisRequest:
    """Request for text-to-speech rendering."""

    text: str
    voice: str = "default"
    speed: float = 1.0
    pitch: float = 1.0
    volume: float = 1.0
    emotion: str | None = None


@dataclass(frozen=True, slots=True)
class SpeechSynthesisResult:
    """Outcome of a text-to-speech request."""

    request_id: UUID
    voice: str
    text: str
    duration_seconds: float
    interrupted: bool = False


@dataclass
class VoiceSessionState:
    """Tracks the active voice session."""

    request_id: UUID = field(default_factory=uuid4)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_update_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cancelled: bool = False
    reason: str | None = None

    def touch(self) -> None:
        self.last_update_at = datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class VoiceTurnRequest:
    """Single voice interaction request."""

    samples: tuple[AudioSample, ...] = field(default_factory=tuple)
    response_text: str | None = None
    source: str = "voice"
    request_id: UUID = field(default_factory=uuid4)
    can_interrupt: bool = True


@dataclass(frozen=True, slots=True)
class VoiceTurnResult:
    """Single voice interaction result."""

    request_id: UUID
    wake_word: WakeWordMatch | None
    transcript: Transcript | None
    plan: Plan | None
    speech: SpeechSynthesisResult | None
    ignored: bool = False