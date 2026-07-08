# Cognitive Brain Architecture

The Brain is the central intelligence layer in AION. It receives normalized requests from perception and control modules, builds context, reasons about intent, selects an agent, plans the work, updates memory, and emits observability events through the shared bus.

## Pipeline

```mermaid
flowchart TD
    Input[Normalized Request] --> Intent[Intent Analyzer]
    Intent --> Context[Context Builder]
    Context --> Memory[Memory Retrieval]
    Memory --> Planner[Planner]
    Planner --> Reasoning[Reasoning Engine]
    Reasoning --> Executor[Task Executor]
    Executor --> Response[Response Generator]
    Response --> MemoryUpdate[Memory Update]
    MemoryUpdate --> Output[Response + Plan]
```

## Responsibilities

- Intent recognition across voice, vision, gesture, browser, coding, automation, file manager, and desktop controller inputs.
- Context tracking with conversation history, preferences, current project state, and failure recovery signals.
- Memory retrieval and update through the shared `JsonMemoryStore`.
- Deterministic planning through the existing planner framework.
- Reasoning with a provider abstraction so future LLM backends can be swapped in without changing the runtime contract.
- Event publishing for every stage of the pipeline.

## Runtime Contract

- `BrainService` is the orchestration entry point.
- `BrainModule` is the lifecycle wrapper for the existing module registry.
- `BrainRequest` is the normalized input shape.
- `BrainResponse` carries the selected agent, generated plan, reasoning trace, and response text.

## Sequence

```mermaid
sequenceDiagram
    participant Source as Voice/Vision/Gesture/etc.
    participant Brain as BrainService
    participant Memory as JsonMemoryStore
    participant Planner as RuleBasedPlanner
    participant LLM as LLMProvider
    participant Bus as EventBus

    Source->>Brain: BrainRequest
    Brain->>Bus: BrainRequestReceived
    Brain->>Bus: BrainIntentAnalyzed
    Brain->>Memory: retrieve memories
    Brain->>Bus: BrainContextBuilt
    Brain->>Planner: create plan
    Brain->>Bus: BrainPlanCreated
    Brain->>LLM: reason and generate response
    Brain->>Memory: store turn + outcomes
    Brain->>Bus: BrainResponseGenerated
    Brain-->>Source: BrainResponse
```
