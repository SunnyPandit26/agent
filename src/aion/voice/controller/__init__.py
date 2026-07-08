"""Voice controller facade for AION."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field

from ...core.module import LifecycleModule, ModuleInfo
from ..models import AudioSample, VoiceTurnRequest, VoiceTurnResult
from ..services import VoiceEngine


@dataclass(slots=True)
class VoiceController:
    """Async controller used by the runtime to interact with voice services."""

    engine: VoiceEngine

    async def handle_turn(self, request: VoiceTurnRequest) -> VoiceTurnResult:
        return await self.engine.process_turn(request)

    async def interrupt(self) -> bool:
        return await self.engine.interrupt()

    async def shutdown(self) -> None:
        await self.engine.shutdown()


@dataclass(slots=True)
class VoiceModule(LifecycleModule):
    """Lifecycle wrapper that lets the voice engine plug into AION."""

    controller: VoiceController
    info: ModuleInfo = field(
        default_factory=lambda: ModuleInfo(
            name="voice",
            version="0.1.0",
            description="AION voice engine",
        )
    )
    _running: bool = field(default=False, init=False, repr=False)
    _listening_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        self._running = True
        self._listening_task = asyncio.create_task(self._continuous_listen_loop())

    def stop(self) -> None:
        self._running = False
        if self._listening_task:
            self._listening_task.cancel()
            self._listening_task = None

    def status(self) -> str:
        return "running" if self._running else "stopped"

    async def _continuous_listen_loop(self) -> None:
        """Continuously records audio in background and processes wake words."""
        from ..providers import record_microphone

        temp_file = "continuous_mic_temp.wav"
        loop = asyncio.get_running_loop()

        # Let system boot finish
        await asyncio.sleep(1.0)

        while self._running:
            try:
                # Record 3.5 seconds from physical microphone in thread pool
                success = await loop.run_in_executor(None, record_microphone, temp_file, 3.5)
                if not self._running:
                    break
                if not success or not os.path.exists(temp_file):
                    await asyncio.sleep(0.5)
                    continue

                # Read audio bytes
                with open(temp_file, "rb") as f:
                    audio_bytes = f.read()

                # Cleanup file
                try:
                    os.unlink(temp_file)
                except Exception:
                    pass

                # Process turn (engine automatically checks wake word)
                request = VoiceTurnRequest(samples=(AudioSample(audio=audio_bytes),))
                result = await self.controller.handle_turn(request)

                if result and not result.ignored:
                    print(f"\n[Voice Assistant] Detected: {result.transcript.text if result.transcript else ''}")
                    print(f"[Voice Assistant] Plan:       {result.plan.goal if result.plan else ''}")
                    if result.speech:
                        print(f"[Voice Assistant] Speaking:   {result.speech.text}")

            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(1.0)

        # Final cleanup
        if os.path.exists(temp_file):
            try:
                os.unlink(temp_file)
            except Exception:
                pass