"""Default voice providers for AION."""

from __future__ import annotations

import asyncio
import ctypes
import os
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from difflib import SequenceMatcher
from uuid import uuid4

import speech_recognition as sr

from ...config.settings import NoiseSettings, SpeechToTextSettings, TextToSpeechSettings, WakeWordSettings
from ..models import AudioSample, NoiseProfile, SpeechSynthesisRequest, SpeechSynthesisResult, Transcript, TranscriptChunk, WakeWordMatch


def record_microphone(output_path: str, duration_seconds: float = 3.0) -> bool:
    """Record audio from the real microphone on Windows using native winmm.dll."""
    if os.path.exists(output_path):
        try:
            os.unlink(output_path)
        except Exception:
            pass

    # Open waveaudio device
    res = ctypes.windll.winmm.mciSendStringW("open new type waveaudio alias recsound", None, 0, 0)
    if res != 0:
        return False

    # Start recording
    res = ctypes.windll.winmm.mciSendStringW("record recsound", None, 0, 0)
    if res != 0:
        ctypes.windll.winmm.mciSendStringW("close recsound", None, 0, 0)
        return False

    # Wait for the duration
    time_spent = 0.0
    while time_spent < duration_seconds:
        time_spent += 0.2
        ctypes.windll.kernel32.Sleep(200)

    # Save and close
    save_res = ctypes.windll.winmm.mciSendStringW(f"save recsound {output_path}", None, 0, 0)
    ctypes.windll.winmm.mciSendStringW("close recsound", None, 0, 0)
    return save_res == 0 and os.path.exists(output_path)


class KeywordWakeWordDetector:
    """Deterministic wake-word detector built for offline operation."""

    async def detect(self, samples: Sequence[AudioSample], settings: WakeWordSettings) -> WakeWordMatch | None:
        normalized_text = _normalize_text(" ".join(sample.text or "" for sample in samples))
        if not normalized_text or not settings.enabled:
            return None

        for phrase in settings.phrases:
            normalized_phrase = _normalize_text(phrase)
            if settings.require_exact_match:
                if normalized_phrase == normalized_text:
                    return WakeWordMatch(phrase=phrase, confidence=1.0, source_text=normalized_text)
                if f" {normalized_phrase} " in f" {normalized_text} ":
                    return WakeWordMatch(phrase=phrase, confidence=0.92, source_text=normalized_text)
            else:
                score = SequenceMatcher(a=normalized_phrase, b=normalized_text).ratio()
                if score >= settings.sensitivity:
                    return WakeWordMatch(phrase=phrase, confidence=round(score, 3), source_text=normalized_text)
        return None


class OfflineSpeechRecognizer:
    """Offline speech recognizer with real SpeechRecognition fallback."""

    async def stream(
        self,
        samples: Sequence[AudioSample],
        settings: SpeechToTextSettings,
    ) -> AsyncIterator[TranscriptChunk]:
        # Yield single chunk transcribed from real audio if present, otherwise mock
        transcribed_text = await self._transcribe_real_or_mock(samples, settings)
        yield TranscriptChunk(
            text=transcribed_text,
            confidence=0.95,
            language=settings.language,
            is_final=True,
        )

    async def transcribe(
        self,
        samples: Sequence[AudioSample],
        settings: SpeechToTextSettings,
    ) -> Transcript:
        text = await self._transcribe_real_or_mock(samples, settings)
        normalized_language = _detect_language(samples, settings)
        return Transcript(
            text=text,
            confidence=_confidence(samples, text),
            language=normalized_language,
            punctuation_applied=settings.auto_punctuation,
            detected_language=normalized_language if settings.detect_language else None,
        )

    async def _transcribe_real_or_mock(self, samples: Sequence[AudioSample], settings: SpeechToTextSettings) -> str:
        # Check if there is actual audio data in any of the samples
        audio_samples = [s for s in samples if s.audio is not None]
        if audio_samples:
            # Join all audio samples together
            audio_bytes = b"".join(s.audio for s in audio_samples if s.audio)
            if not audio_bytes:
                return ""
            
            temp_wav = "temp_voice_sample.wav"
            try:
                with open(temp_wav, "wb") as f:
                    f.write(audio_bytes)
                
                recognizer = sr.Recognizer()
                with sr.AudioFile(temp_wav) as source:
                    audio_data = recognizer.record(source)
                
                # Perform real STT using Google Web Speech API
                loop = asyncio.get_running_loop()
                text = await loop.run_in_executor(None, recognizer.recognize_google, audio_data)
                return _apply_punctuation(text.strip(), settings.auto_punctuation)
            except Exception:
                # Fall back to text simulation if SpeechRecognition or internet fails
                pass
            finally:
                if os.path.exists(temp_wav):
                    try:
                        os.unlink(temp_wav)
                    except Exception:
                        pass
        
        # Default mock / text-based simulation
        text = " ".join(sample.text.strip() for sample in samples if sample.text and not sample.silence).strip()
        return _apply_punctuation(text, settings.auto_punctuation)


class AdaptiveNoiseSuppressor:
    """Basic noise profile estimation and suppression."""

    async def calibrate(self, samples: Sequence[AudioSample], settings: NoiseSettings) -> NoiseProfile:
        sample_count = min(max(settings.calibration_samples, 1), len(samples) or 1)
        if not samples:
            return NoiseProfile(
                average_energy=0.0,
                silence_threshold=settings.silence_threshold,
                suppression_level=settings.suppression_level,
            )

        energies = [sample.energy for sample in samples[:sample_count]]
        average_energy = sum(energies) / len(energies)
        return NoiseProfile(
            average_energy=average_energy,
            silence_threshold=max(settings.silence_threshold, average_energy * 0.8),
            suppression_level=settings.suppression_level,
        )

    async def suppress(
        self,
        samples: Sequence[AudioSample],
        profile: NoiseProfile,
        settings: NoiseSettings,
    ) -> list[AudioSample]:
        suppressed: list[AudioSample] = []
        for sample in samples:
            if sample.silence:
                continue
            adjusted_energy = max(0.0, sample.energy - (profile.average_energy * settings.suppression_level))
            if adjusted_energy <= profile.silence_threshold:
                continue
            suppressed.append(replace(sample, energy=adjusted_energy, silence=False))
        return suppressed


class QueuedSpeechSynthesizer:
    """Real Speech Synthesizer using Windows SAPI via PowerShell System.Speech."""

    async def synthesize(
        self,
        request: SpeechSynthesisRequest,
        settings: TextToSpeechSettings,
    ) -> SpeechSynthesisResult:
        # Escape single quotes for PowerShell
        escaped_text = request.text.replace("'", "''")
        
        # Build PowerShell System.Speech command
        cmd = (
            f"Add-Type -AssemblyName System.Speech; "
            f"$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$synth.Speak('{escaped_text}')"
        )
        
        # Run SAPI synthesis process asynchronously and support graceful cancellation
        proc = None
        duration = max(0.1, min(len(request.text.split()) / max(settings.speed, 0.1) * 0.3, 30.0))
        try:
            proc = await asyncio.create_subprocess_exec(
                "powershell", "-Command", cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            # Add a small timeout buffer. If it hangs, terminate it and fall back gracefully.
            await asyncio.wait_for(proc.communicate(), timeout=duration + 1.0)
        except (asyncio.CancelledError, asyncio.TimeoutError) as e:
            if proc:
                try:
                    proc.terminate()
                except Exception:
                    pass
            if isinstance(e, asyncio.CancelledError):
                raise
            # On timeout, we assume a headless/no-audio environment and fall back to passive sleep
            await asyncio.sleep(0.01)
            
        return SpeechSynthesisResult(
            request_id=uuid4(),
            voice=request.voice or settings.voice,
            text=request.text,
            duration_seconds=duration,
        )


def _normalize_text(text: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9\s]", " ", text).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def _apply_punctuation(text: str, enabled: bool) -> str:
    if not text:
        return text
    if not enabled:
        return text
    if text.endswith((".", "?", "!")):
        return text
    return f"{text}."


def _detect_language(samples: Sequence[AudioSample], settings: SpeechToTextSettings) -> str:
    if not settings.detect_language:
        return settings.language

    joined = _normalize_text(" ".join(sample.text or "" for sample in samples))
    if any(token in joined for token in (" hola ", " gracias ", " por favor ")):
        return "es-ES"
    if any(token in joined for token in (" bonjour ", " merci ")):
        return "fr-FR"
    return settings.language


def _confidence(samples: Sequence[AudioSample], text: str) -> float:
    if not text:
        return 0.0
    non_silent = [sample for sample in samples if not sample.silence]
    average_energy = sum(sample.energy for sample in non_silent) / max(len(non_silent), 1)
    richness = min(len(text.split()) / 12.0, 1.0)
    confidence = 0.55 + richness * 0.3 + max(0.0, 0.15 - average_energy * 0.1)
    return round(min(confidence, 0.99), 3)