# Voice Engine

The AION voice engine is built as a replaceable module that reuses the existing runtime bootstrap, event bus, planner, memory store, and configuration system.

## What it does

- Detects configured wake words before processing speech.
- Transcribes command audio with offline-first defaults.
- Publishes structured voice events on the core event bus.
- Persists transcripts and generated plan summaries to durable memory.
- Serializes speech synthesis requests through a queue with interrupt support.
- Exposes all behavior through typed service boundaries so providers can be swapped later.

## Configuration

Voice settings live under `RuntimeSettings.voice` and cover:

- wake words
- speech-to-text provider behavior
- text-to-speech provider behavior
- session overlap and timeout rules
- noise suppression and calibration
- microphone and speaker identifiers

## Runtime entry point

Build the module with `aion.voice.build_voice_module(...)` and register it with the existing `AionApp` module registry.
