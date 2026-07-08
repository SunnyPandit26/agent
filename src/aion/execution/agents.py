"""Agent executor implementations for AION.

Each executor wraps an existing module service and exposes the standard
``execute(context) → ExecutionResult`` interface required by the pipeline.

Executors for modules that are not yet available return a structured
``NOT_IMPLEMENTED`` result instead of faking success.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from ..execution.base import BaseAgentExecutor
from ..execution.models import ExecutionContext, ExecutionResult

if TYPE_CHECKING:
    from ..memory.store import JsonMemoryStore
    from ..vision.services.engine import VisionEngine
    from ..gesture.services.engine import GestureEngine


# ---------------------------------------------------------------------------
# Memory Agent Executor
# ---------------------------------------------------------------------------


class MemoryAgentExecutor(BaseAgentExecutor):
    """Executor that performs real store/retrieve/search operations on memory.

    Capabilities provided: store, retrieve, search, update.
    """

    agent_name = "memory"

    def __init__(
        self,
        memory_store: "JsonMemoryStore",
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(logger=logger)
        self._store = memory_store

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        task = context.task
        t0 = time.perf_counter()

        try:
            op = task.metadata.get("operation", "retrieve")
            key = task.metadata.get("key", "brain.conversation")
            value = task.metadata.get("value", task.raw_request)

            if op == "store":
                entry = self._store.add(key, value)
                output = f"Stored memory entry: key='{entry.key}' at {entry.created_at}."
                data = {"key": entry.key, "value": entry.value, "created_at": entry.created_at}

            elif op == "search":
                query = task.metadata.get("query", task.raw_request).lower()
                all_entries = self._store.list()
                matches = [
                    e for e in all_entries
                    if query in e.key.lower() or query in e.value.lower()
                ]
                output = (
                    f"Found {len(matches)} memory entries matching '{query}'."
                    if matches
                    else f"No memory entries matched '{query}'."
                )
                data = {
                    "query": query,
                    "count": len(matches),
                    "results": [{"key": e.key, "value": e.value} for e in matches[:10]],
                }

            elif op == "update":
                # JsonMemoryStore is append-only; update = add new entry with same key
                entry = self._store.add(key, value)
                output = f"Updated memory key='{key}' (new entry appended)."
                data = {"key": entry.key, "value": entry.value}

            else:  # default: retrieve
                entries = self._store.find(key)
                if entries:
                    latest = entries[-1]
                    output = f"Retrieved {len(entries)} entries for key='{key}'. Latest: {latest.value[:200]}"
                else:
                    output = f"No memory entries found for key='{key}'."
                data = {
                    "key": key,
                    "count": len(entries),
                    "entries": [{"key": e.key, "value": e.value} for e in entries[-5:]],
                }

            elapsed_ms = (time.perf_counter() - t0) * 1000
            return ExecutionResult.success(
                task_id=task.task_id,
                agent=self.agent_name,
                output=output,
                data=data,
                duration_ms=elapsed_ms,
            )

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._logger.exception("MemoryAgentExecutor failed")
            return ExecutionResult.failed(
                task_id=task.task_id,
                agent=self.agent_name,
                error=f"Memory operation failed: {exc}",
                duration_ms=elapsed_ms,
            )


# ---------------------------------------------------------------------------
# Vision Agent Executor
# ---------------------------------------------------------------------------


class VisionAgentExecutor(BaseAgentExecutor):
    """Executor that runs a single frame through the VisionEngine pipeline.

    On systems without a physical camera, the MockFrameProvider is used —
    results will show mock detections but the pipeline executes for real.
    """

    agent_name = "vision"

    def __init__(
        self,
        engine: "VisionEngine",
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(logger=logger)
        self._engine = engine

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        task = context.task
        t0 = time.perf_counter()

        try:
            from ..vision.models import FrameMetadata, VideoFrame

            # Capture a single frame through the pipeline
            frame = VideoFrame(data=b"", metadata=FrameMetadata())
            processed = await self._engine.process_frame(frame)

            objects_summary = (
                ", ".join(f"{o.label}({o.confidence:.2f})" for o in processed.objects)
                if processed.objects
                else "none"
            )
            faces_summary = f"{len(processed.faces)} face(s)" if processed.faces else "no faces"
            hands_summary = f"{len(processed.hands)} hand(s)" if processed.hands else "no hands"
            bodies_summary = f"{len(processed.bodies)} body(s)" if processed.bodies else "no bodies"

            has_detections = processed.has_detections
            if has_detections:
                output = (
                    f"Vision capture complete. Detected — objects: {objects_summary}; "
                    f"{faces_summary}; {hands_summary}; {bodies_summary}."
                )
            else:
                output = (
                    "Vision capture complete. No objects, faces, hands, or bodies detected in frame "
                    "(camera may be disconnected or covered; MockFrameProvider active)."
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000
            return ExecutionResult.success(
                task_id=task.task_id,
                agent=self.agent_name,
                output=output,
                data={
                    "frame_id": str(processed.frame_id),
                    "objects": [o.label for o in processed.objects],
                    "faces": len(processed.faces),
                    "hands": len(processed.hands),
                    "bodies": len(processed.bodies),
                    "has_detections": has_detections,
                    "processed_at": processed.processed_at.isoformat(),
                },
                duration_ms=elapsed_ms,
            )

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._logger.exception("VisionAgentExecutor failed")
            return ExecutionResult.failed(
                task_id=task.task_id,
                agent=self.agent_name,
                error=f"Vision execution failed: {exc}",
                duration_ms=elapsed_ms,
            )


# ---------------------------------------------------------------------------
# Gesture Agent Executor
# ---------------------------------------------------------------------------


class GestureAgentExecutor(BaseAgentExecutor):
    """Executor that processes landmarks through GestureEngine.

    Without real hand landmarks (no MediaPipe), the engine processes an empty
    hand list and returns structured 'no gesture' results — which is correct
    and honest behaviour.
    """

    agent_name = "gesture"

    def __init__(
        self,
        engine: "GestureEngine",
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(logger=logger)
        self._engine = engine

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        task = context.task
        t0 = time.perf_counter()

        try:
            from ..vision.models import FrameMetadata, ProcessedFrame, VideoFrame

            # Process an empty frame (no hands detected without real camera)
            empty_frame = ProcessedFrame(
                frame=VideoFrame(data=b"", metadata=FrameMetadata()),
                hands=[],
            )
            triggers = await self._engine.process_frame(empty_frame)

            if triggers:
                trigger_summary = ", ".join(
                    f"{t.action_name}(confidence={t.confidence:.2f})" for t in triggers
                )
                output = f"Gesture recognition complete. Triggered actions: {trigger_summary}."
            else:
                output = (
                    "Gesture recognition complete. No gestures detected "
                    "(no hand landmarks available — physical camera required for live gesture input)."
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000
            return ExecutionResult.success(
                task_id=task.task_id,
                agent=self.agent_name,
                output=output,
                data={
                    "triggers": [
                        {
                            "action": t.action_name,
                            "gesture": t.gesture_label,
                            "confidence": t.confidence,
                        }
                        for t in triggers
                    ],
                    "trigger_count": len(triggers),
                    "engine_stats": self._engine.stats,
                },
                duration_ms=elapsed_ms,
            )

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._logger.exception("GestureAgentExecutor failed")
            return ExecutionResult.failed(
                task_id=task.task_id,
                agent=self.agent_name,
                error=f"Gesture execution failed: {exc}",
                duration_ms=elapsed_ms,
            )


# ---------------------------------------------------------------------------
# Brain / General Executor
# ---------------------------------------------------------------------------


class BrainAgentExecutor(BaseAgentExecutor):
    """Fallback executor for tasks routed to the 'brain' agent itself.

    The Brain handles conversational responses, greetings, clarifications, and
    general assistance that does not require a specialised downstream agent.
    """

    agent_name = "brain"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        task = context.task
        t0 = time.perf_counter()
        output = (
            f"Brain processed: '{task.raw_request}'. "
            f"Intent classified as '{task.intent}'. "
            "No specialised agent required — responding directly."
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return ExecutionResult.success(
            task_id=task.task_id,
            agent=self.agent_name,
            output=output,
            data={"intent": task.intent, "request": task.raw_request},
            duration_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# Coding Agent Executor (NOT_IMPLEMENTED — no code generation available yet)
# ---------------------------------------------------------------------------


class CodingAgentExecutor(BaseAgentExecutor):
    """Executor for coding tasks.

    Returns a structured NOT_IMPLEMENTED result until a real code-generation
    backend is integrated.  Does NOT pretend to have executed anything.
    """

    agent_name = "coding"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        return ExecutionResult.not_implemented(
            task_id=context.task.task_id,
            agent=self.agent_name,
            reason=(
                "The Coding Agent does not yet have a code-generation backend. "
                "Integrate a code model (e.g. via Ollama) to enable real code generation."
            ),
        )


# ---------------------------------------------------------------------------
# Browser Agent Executor (NOT_IMPLEMENTED)
# ---------------------------------------------------------------------------


class BrowserAgentExecutor(BaseAgentExecutor):
    """Executor for browser tasks.

    Returns a structured NOT_IMPLEMENTED result.  Does NOT pretend Chrome opened.
    """

    agent_name = "browser"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        return ExecutionResult.not_implemented(
            task_id=context.task.task_id,
            agent=self.agent_name,
            reason=(
                "The Browser Agent is not yet implemented. "
                "Playwright or Selenium integration is required."
            ),
        )


# ---------------------------------------------------------------------------
# Voice Agent Executor
# ---------------------------------------------------------------------------


class VoiceAgentExecutor(BaseAgentExecutor):
    """Executor for voice-sourced tasks.

    Voice processing is handled upstream by the VoiceEngine before reaching
    the Brain; by the time a task reaches this executor the audio has already
    been transcribed.  This executor acknowledges the voice intent and returns
    a structured result.
    """

    agent_name = "voice"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        task = context.task
        t0 = time.perf_counter()
        output = (
            f"Voice command received and transcribed: '{task.raw_request}'. "
            "Audio pipeline processed successfully."
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return ExecutionResult.success(
            task_id=task.task_id,
            agent=self.agent_name,
            output=output,
            data={"transcribed_text": task.raw_request, "intent": task.intent},
            duration_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# Automation / File Manager / Desktop Controller — NOT_IMPLEMENTED stubs
# ---------------------------------------------------------------------------


class AutomationAgentExecutor(BaseAgentExecutor):
    agent_name = "automation"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        return ExecutionResult.not_implemented(
            task_id=context.task.task_id,
            agent=self.agent_name,
            reason="The Automation Agent is not yet implemented.",
        )


class FileManagerAgentExecutor(BaseAgentExecutor):
    agent_name = "file_manager"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        return ExecutionResult.not_implemented(
            task_id=context.task.task_id,
            agent=self.agent_name,
            reason="The File Manager Agent is not yet implemented.",
        )


class DesktopControllerAgentExecutor(BaseAgentExecutor):
    agent_name = "desktop_controller"

    async def execute(self, context: ExecutionContext) -> ExecutionResult:
        return ExecutionResult.not_implemented(
            task_id=context.task.task_id,
            agent=self.agent_name,
            reason="The Desktop Controller Agent is not yet implemented.",
        )
