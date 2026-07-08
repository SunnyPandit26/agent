# Voice Developer Notes

## Conventions

- Keep providers small and swappable.
- Prefer async APIs so audio and synthesis work never blocks the runtime.
- Use the existing `EventBus` instead of direct callbacks between runtime subsystems.
- Persist only durable voice artifacts, such as transcripts and plan summaries, into memory.

## Extension points

- Replace `KeywordWakeWordDetector` when a real wake-word engine is available.
- Replace `OfflineSpeechRecognizer` with a streaming provider that can read microphone frames.
- Replace `QueuedSpeechSynthesizer` with a hardware-backed TTS adapter.
- Extend `VoiceEngine` only when a new control-flow step is truly shared across providers.

## Testing strategy

- Unit test each provider with fake audio samples.
- Integration test the voice module through `build_voice_module(...)`.
- Use the existing in-repo `JsonMemoryStore` and `EventBus` in tests so the module is exercised the same way production will use it.
