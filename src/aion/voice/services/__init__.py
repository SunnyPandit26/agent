"""Voice orchestration services for AION."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from ...config.settings import RuntimeSettings, TextToSpeechSettings
from ...core.event_bus import EventBus
from ...brain import BrainRequest, BrainService, BrainSource
from ..engines import NoiseSuppressor, SpeechRecognizer, SpeechSynthesizer, WakeWordDetector
from ..events import speech_ended, speech_started, tts_ended, tts_started, transcript_ready, wake_word_detected, voice_error
from ..models import AudioSample, SpeechSynthesisRequest, SpeechSynthesisResult, Transcript, VoiceSessionState, VoiceTurnRequest, VoiceTurnResult, WakeWordMatch


class VoiceError(RuntimeError):
    """Base error for voice orchestration failures."""


class VoiceBusyError(VoiceError):
    """Raised when a session is already in progress."""


class VoiceTimeoutError(VoiceError):
    """Raised when a voice stage exceeds its configured timeout."""


class VoiceInterruptedError(VoiceError):
    """Raised when queued speech is interrupted."""


class VoiceSessionManager:
    """Tracks the active voice turn and prevents overlap."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._active: VoiceSessionState | None = None

    @property
    def active_session(self) -> VoiceSessionState | None:
        return self._active

    async def cancel_active(self, *, reason: str = "cancelled") -> bool:
        async with self._lock:
            if self._active is None:
                return False
            self._active.cancelled = True
            self._active.reason = reason
            self._active.touch()
            return True

    @asynccontextmanager
    async def session(self, request_id: UUID, *, allow_overlap: bool):
        async with self._lock:
            if self._active is not None and not allow_overlap:
                raise VoiceBusyError("A voice session is already active.")
            state = VoiceSessionState(request_id=request_id)
            self._active = state

        try:
            yield state
        finally:
            async with self._lock:
                if self._active is not None and self._active.request_id == request_id:
                    self._active.reason = self._active.reason or "completed"
                    self._active.touch()
                    self._active = None


@dataclass(slots=True)
class _QueuedSpeechJob:
    request: SpeechSynthesisRequest
    settings: TextToSpeechSettings
    future: asyncio.Future[SpeechSynthesisResult]


class SpeechOutputQueue:
    """Serialize speech synthesis requests and support interruption."""

    def __init__(self, synthesizer: SpeechSynthesizer, *, logger: logging.Logger | None = None) -> None:
        self._synthesizer = synthesizer
        self._logger = logger or logging.getLogger(__name__)
        self._queue: asyncio.Queue[_QueuedSpeechJob | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._current_task: asyncio.Task[SpeechSynthesisResult] | None = None
        self._shutdown = False
        self._started = asyncio.Event()

    async def speak(self, request: SpeechSynthesisRequest, settings: TextToSpeechSettings) -> SpeechSynthesisResult:
        if self._shutdown:
            raise VoiceInterruptedError("The speech queue has been shut down.")
        await self._ensure_worker()

        loop = asyncio.get_running_loop()
        future: asyncio.Future[SpeechSynthesisResult] = loop.create_future()
        await self._queue.put(_QueuedSpeechJob(request=request, settings=settings, future=future))
        return await future

    async def interrupt(self) -> bool:
        interrupted = False
        if self._current_task is not None and not self._current_task.done():
            self._current_task.cancel()
            interrupted = True

        while not self._queue.empty():
            item = self._queue.get_nowait()
            if isinstance(item, _QueuedSpeechJob) and not item.future.done():
                item.future.set_exception(VoiceInterruptedError("Speech request was interrupted."))
            self._queue.task_done()
            interrupted = True
        return interrupted

    async def shutdown(self) -> None:
        self._shutdown = True
        if self._worker_task is None:
            return
        await self._queue.put(None)
        await self._worker_task

    async def _ensure_worker(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._worker_task = asyncio.create_task(self._run(), name="aion-voice-tts")
        await self._started.wait()

    async def _run(self) -> None:
        self._started.set()
        try:
            while True:
                item = await self._queue.get()
                try:
                    if item is None:
                        return

                    self._current_task = asyncio.create_task(
                        self._synthesizer.synthesize(item.request, item.settings),
                        name="aion-voice-tts-job",
                    )
                    try:
                        result = await self._current_task
                    except asyncio.CancelledError:
                        if not item.future.done():
                            item.future.set_exception(VoiceInterruptedError("Speech request was interrupted."))
                        self._logger.debug("Speech job cancelled")
                        continue
                    except Exception as exc:
                        if not item.future.done():
                            item.future.set_exception(exc)
                        self._logger.exception("Speech synthesis failed")
                    else:
                        if not item.future.done():
                            item.future.set_result(result)
                finally:
                    self._current_task = None
                    self._queue.task_done()
        finally:
            self._started.clear()


class VoiceEngine:
    """Coordinates wake-word detection, transcription, planning, memory, and synthesis."""

    def __init__(
        self,
        *,
        settings: RuntimeSettings,
        event_bus: EventBus,
        brain_service: BrainService,
        wake_word_detector: WakeWordDetector,
        speech_recognizer: SpeechRecognizer,
        speech_synthesizer: SpeechSynthesizer,
        noise_suppressor: NoiseSuppressor,
        session_manager: VoiceSessionManager | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._event_bus = event_bus
        self._brain_service = brain_service
        self._wake_word_detector = wake_word_detector
        self._speech_recognizer = speech_recognizer
        self._noise_suppressor = noise_suppressor
        self._speech_queue = SpeechOutputQueue(speech_synthesizer, logger=logger)
        self._session_manager = session_manager or VoiceSessionManager()
        self._logger = logger or logging.getLogger(__name__)

    async def process_turn(self, request: VoiceTurnRequest) -> VoiceTurnResult:
        timeout_seconds = self._settings.voice.session.timeout_seconds
        try:
            if timeout_seconds > 0:
                return await asyncio.wait_for(self._process_turn(request), timeout_seconds)
            return await self._process_turn(request)
        except asyncio.TimeoutError as exc:
            error = VoiceTimeoutError("Voice turn timed out.")
            await self._publish(voice_error(error))
            raise error from exc

    async def interrupt(self) -> bool:
        return await self._speech_queue.interrupt()

    async def shutdown(self) -> None:
        await self._speech_queue.shutdown()

    async def _process_turn(self, request: VoiceTurnRequest) -> VoiceTurnResult:
        async with self._session_manager.session(
            request.request_id,
            allow_overlap=self._settings.voice.session.allow_overlap,
        ):
            normalized_samples = await self._normalize_audio(request.samples)
            wake_word = await self._match_wake_word(normalized_samples)
            if self._settings.voice.wake_words.enabled and wake_word is None:
                return VoiceTurnResult(
                    request_id=request.request_id,
                    wake_word=None,
                    transcript=None,
                    plan=None,
                    speech=None,
                    ignored=True,
                )

            if wake_word is not None:
                await self._publish(wake_word_detected(wake_word))

            await self._publish(speech_started(request))
            command_samples = self._strip_wake_word(normalized_samples, wake_word)
            transcript = await self._transcribe(command_samples)
            if transcript.confidence < self._settings.voice.speech_to_text.confidence_threshold:
                raise VoiceError("Transcript confidence below threshold.")

            await self._publish(transcript_ready(transcript))
            brain_response = await self._brain_service.process_request(
                BrainRequest(
                    text=transcript.text,
                    source=BrainSource.VOICE,
                    conversation_id=str(request.request_id),
                    response_hint=request.response_text,
                    metadata={"wake_word": wake_word.phrase if wake_word else None},
                    allow_long_running=False,
                    can_interrupt=request.can_interrupt,
                )
            )

            speech = None
            if brain_response.decision.response_text:
                await self._publish(tts_started(brain_response.decision.response_text))
                speech = await self._speak(brain_response.decision.response_text)
                await self._publish(tts_ended(speech))

            await self._publish(speech_ended(request))
            return VoiceTurnResult(
                request_id=request.request_id,
                wake_word=wake_word,
                transcript=transcript,
                plan=brain_response.plan,
                speech=speech,
            )

    async def _match_wake_word(self, samples: tuple[AudioSample, ...]) -> WakeWordMatch | None:
        return await self._wake_word_detector.detect(samples, self._settings.voice.wake_words)

    async def _transcribe(self, samples: tuple[AudioSample, ...]) -> Transcript:
        stt = self._settings.voice.speech_to_text
        if stt.streaming:
            chunks: list[Transcript] = []
            async for chunk in self._speech_recognizer.stream(samples, stt):
                chunks.append(
                    Transcript(
                        text=chunk.text,
                        confidence=chunk.confidence,
                        language=chunk.language,
                        punctuation_applied=stt.auto_punctuation,
                        detected_language=chunk.language if stt.detect_language else None,
                    )
                )
            if chunks:
                return chunks[-1]

        if stt.timeout_seconds > 0:
            return await asyncio.wait_for(self._speech_recognizer.transcribe(samples, stt), stt.timeout_seconds)
        return await self._speech_recognizer.transcribe(samples, stt)

    async def _normalize_audio(self, samples: tuple[AudioSample, ...]) -> tuple[AudioSample, ...]:
        if not samples or not self._settings.voice.noise.enabled:
            return samples
        profile = await self._noise_suppressor.calibrate(samples, self._settings.voice.noise)
        normalized = await self._noise_suppressor.suppress(samples, profile, self._settings.voice.noise)
        return tuple(normalized)

    async def _speak(self, text: str) -> SpeechSynthesisResult:
        tts = self._settings.voice.text_to_speech
        request = SpeechSynthesisRequest(
            text=text,
            voice=tts.voice,
            speed=tts.speed,
            pitch=tts.pitch,
            volume=tts.volume,
        )
        if tts.timeout_seconds > 0:
            return await asyncio.wait_for(self._speech_queue.speak(request, tts), tts.timeout_seconds)
        return await self._speech_queue.speak(request, tts)

    async def _publish(self, event: Any) -> None:
        await self._event_bus.publish(event)

    def _strip_wake_word(
        self,
        samples: tuple[AudioSample, ...],
        wake_word: WakeWordMatch | None,
    ) -> tuple[AudioSample, ...]:
        if wake_word is None or not samples:
            return samples

        first_sample = samples[0]
        if not first_sample.text:
            return samples

        pattern = re.compile(rf"^\s*{re.escape(wake_word.phrase)}[\s,.:;!\-]*", re.IGNORECASE)
        stripped_text = pattern.sub("", first_sample.text, count=1).strip()
        if stripped_text == first_sample.text.strip():
            normalized_first = self._normalize_text_value(first_sample.text)
            normalized_phrase = self._normalize_text_value(wake_word.phrase)
            if normalized_first != normalized_phrase:
                return samples

        if stripped_text:
            return (AudioSample(text=stripped_text, audio=first_sample.audio, energy=first_sample.energy, silence=first_sample.silence, timestamp=first_sample.timestamp), *samples[1:])
        return samples[1:]

    def _normalize_text_value(self, text: str) -> str:
        normalized = re.sub(r"[^a-zA-Z0-9\s]", " ", text).lower()
        return re.sub(r"\s+", " ", normalized).strip()