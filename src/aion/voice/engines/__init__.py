"""Voice engine contracts for AION."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from ...config.settings import NoiseSettings, SpeechToTextSettings, TextToSpeechSettings, WakeWordSettings
from ..models import AudioSample, NoiseProfile, SpeechSynthesisRequest, SpeechSynthesisResult, Transcript, TranscriptChunk, WakeWordMatch


class WakeWordDetector(Protocol):
    """Detect configured wake words from audio samples."""

    async def detect(self, samples: Sequence[AudioSample], settings: WakeWordSettings) -> WakeWordMatch | None:
        raise NotImplementedError


class SpeechRecognizer(Protocol):
    """Convert audio samples into text."""

    async def stream(
        self,
        samples: Sequence[AudioSample],
        settings: SpeechToTextSettings,
    ) -> AsyncIterator[TranscriptChunk]:
        raise NotImplementedError

    async def transcribe(
        self,
        samples: Sequence[AudioSample],
        settings: SpeechToTextSettings,
    ) -> Transcript:
        raise NotImplementedError


class NoiseSuppressor(Protocol):
    """Normalize microphone input before recognition."""

    async def calibrate(self, samples: Sequence[AudioSample], settings: NoiseSettings) -> NoiseProfile:
        raise NotImplementedError

    async def suppress(
        self,
        samples: Sequence[AudioSample],
        profile: NoiseProfile,
        settings: NoiseSettings,
    ) -> list[AudioSample]:
        raise NotImplementedError


class SpeechSynthesizer(Protocol):
    """Render text to natural speech."""

    async def synthesize(
        self,
        request: SpeechSynthesisRequest,
        settings: TextToSpeechSettings,
    ) -> SpeechSynthesisResult:
        raise NotImplementedError