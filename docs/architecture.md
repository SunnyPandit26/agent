# AION Architecture

## Principles

- Keep each module independent and replaceable.
- Push all external effects behind explicit service boundaries.
- Prefer small domain interfaces over shared utility sprawl.
- Make bootstrap, configuration, and observability available before feature growth.

## Runtime Layers

1. Bootstrap: loads configuration, sets up logging, and wires the module registry.
2. Brain: coordinates intent, routing, reasoning, and high-level orchestration.
3. Planner: decomposes goals into ordered actions.
4. Memory: stores durable facts, session notes, and execution history.
5. Automation: executes approved actions against Windows, files, browser, and terminal.
6. Perception: voice, vision, OCR, gesture, and eye tracking.
7. UI: presents status, control, and recovery surfaces.

## Cognitive Brain

The Brain is the central orchestration layer for all requests coming from perception or control surfaces.

```mermaid
flowchart TD
	Voice[Voice] --> Brain[Brain]
	Vision[Vision] --> Brain
	Gesture[Gesture] --> Brain
	Browser[Browser] --> Brain
	Coding[Coding] --> Brain
	Automation[Automation] --> Brain
	FileManager[File Manager] --> Brain
	Desktop[Desktop Controller] --> Brain
	Brain --> Planner[Planner]
	Brain --> Memory[Memory]
	Brain --> Bus[EventBus]
	Brain --> LLM[LLM Provider]
	Brain --> UI[Response Generation]
```

```mermaid
sequenceDiagram
	participant Source as Voice/Vision/Gesture/etc.
	participant Brain as BrainService
	participant Memory as JsonMemoryStore
	participant Planner as RuleBasedPlanner
	participant Bus as EventBus
	participant LLM as LLMProvider

	Source->>Brain: normalized request
	Brain->>Bus: BrainRequestReceived
	Brain->>Memory: retrieve context
	Brain->>Bus: BrainContextBuilt
	Brain->>Planner: create plan
	Brain->>LLM: reason / generate response
	Brain->>Memory: store state + outcome
	Brain->>Bus: BrainResponseGenerated
	Brain-->>Source: response + plan
```

## Core Messaging

- The event bus lives in `aion.core.event_bus` and stays independent from higher-level modules.
- Events are queued by priority and dispatched through a single async worker.
- Subscriptions can target a specific event name or provide a filter predicate.
- Handlers may be synchronous or asynchronous.
- Shutdown drains the queue before stopping the worker.

## Dependency Injection

- The DI container lives in `aion.core.container` and is intended to become the shared service backbone.
- Services can be registered as singletons, transients, or scoped services.
- Resolution is lazy, so constructors and factories run only when a service is first requested.
- Constructor parameters are resolved automatically from type annotations.
- Interface-to-implementation registration is supported by registering an abstract type or protocol against a concrete implementation.
- Runtime overrides let tests replace a service without changing production registrations.
- The event bus can be registered as a regular service and injected into any module that depends on it.

### Lifecycle

1. Register services with the container.
2. Resolve a root service or a scope.
3. The container recursively resolves constructor dependencies.
4. Singleton services are cached on first use.
5. Transient services are created per resolve.
6. Scoped services are cached inside their scope and released when the scope closes.

### Example

```python
from abc import ABC, abstractmethod

from aion.core.container import ServiceContainer


class Storage(ABC):
	@abstractmethod
	def read(self) -> str:
		raise NotImplementedError


class FileStorage(Storage):
	def read(self) -> str:
		return "ready"


class BrainService:
	def __init__(self, storage: Storage) -> None:
		self.storage = storage


container = ServiceContainer()
container.register_singleton(Storage, implementation=FileStorage)
container.register_transient(BrainService)

service = container.resolve(BrainService)
```

## Initial Implementation Plan

1. Core runtime and configuration.
2. Logging and memory persistence.
3. Planner and task routing.
4. Dependency injection container and service wiring.
5. Cognitive brain orchestration.
6. Desktop control abstractions.
7. Voice and vision adapters.
8. Browser, file, and terminal automation.
9. Plugin system and recovery tooling.
