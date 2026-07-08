# Voice Architecture

The voice engine is intentionally layered so each concern can evolve independently.

```mermaid
flowchart LR
    Mic[Microphone Input] --> Noise[Noise Suppressor]
    Noise --> Wake[Wake Word Detector]
    Wake --> Session[Voice Session Manager]
    Session --> STT[Speech Recognizer]
    STT --> Brain[Brain Service]
    Brain --> Planner[Rule Based Planner]
    Brain --> Memory[Json Memory Store]
    Brain --> Bus[EventBus]
    Brain --> Queue[Speech Output Queue]
    Queue --> TTS[Speech Synthesizer]
    Wake --> Bus
    STT --> Bus
    Queue --> Bus
```

## Notes

- The wake-word detector blocks random speech from becoming an active voice turn.
- The session manager prevents overlapping turns unless the configuration explicitly allows them.
- STT hands the normalized transcript to the Brain, and the Brain owns intent, planning, reasoning, memory updates, and response generation.
- The speech output queue keeps synthesis serialized and supports interruption.
- The event bus remains the only cross-cutting messaging path.

## Sequence

```mermaid
sequenceDiagram
    participant Mic as Microphone
    participant Voice as VoiceEngine
    participant Brain as BrainService
    participant Bus as EventBus
    participant TTS as SpeechOutputQueue

    Mic->>Voice: audio samples
    Voice->>Bus: WakeWordDetected
    Voice->>Bus: SpeechStarted
    Voice->>Brain: transcript request
    Brain->>Bus: BrainIntentAnalyzed / BrainPlanCreated / BrainResponseGenerated
    Brain-->>Voice: plan + response text
    Voice->>TTS: speak response
    TTS->>Bus: TTSStarted / TTSEnded
    Voice->>Bus: SpeechEnded
```
