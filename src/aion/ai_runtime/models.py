"""Core domain models for the AION AI Runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator
from uuid import UUID, uuid4


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ModelState(str, Enum):
    """Lifecycle states for a model managed by the runtime."""

    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    BUSY = "busy"
    UNLOADING = "unloading"
    FAILED = "failed"


class ModelCapability(str, Enum):
    """Canonical capability labels.

    The Brain uses these labels — it never sees model names.
    """

    CHAT = "chat"
    CODING = "coding"
    REASONING = "reasoning"
    VISION = "vision"
    EMBEDDINGS = "embeddings"
    TOOLS = "tools"
    JSON = "json"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    SEARCH = "search"


class InferenceStatus(str, Enum):
    """Outcome of an inference call."""

    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    MODEL_UNAVAILABLE = "model_unavailable"
    FALLBACK = "fallback"


# ---------------------------------------------------------------------------
# Capability Request (Brain → Runtime interface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CapabilityRequest:
    """What the Brain asks for — no model names, no providers.

    The runtime resolves which model and provider to use.
    """

    request_id: UUID = field(default_factory=uuid4)
    capability: str = ModelCapability.CHAT
    prompt: str = ""
    system_prompt: str = ""
    conversation_history: tuple[dict[str, str], ...] = field(default_factory=tuple)
    stream: bool = False
    temperature: float | None = None
    """None = use model default."""
    max_tokens: int | None = None
    timeout_seconds: float | None = None
    """None = use runtime default."""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Inference Result (Runtime → Brain interface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """What the runtime returns to the Brain after execution."""

    request_id: UUID
    status: InferenceStatus
    text: str = ""
    model_used: str = ""
    """Opaque identifier — Brain should not depend on this value."""
    provider_used: str = ""
    capability: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float = 0.0
    was_streaming: bool = False
    was_fallback: bool = False
    error: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def succeeded(self) -> bool:
        return self.status in (InferenceStatus.SUCCESS, InferenceStatus.FALLBACK)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# ---------------------------------------------------------------------------
# Model record (internal registry entry)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModelRecord:
    """Runtime representation of one registered model.

    Mutable — state transitions happen in-place.
    """

    name: str
    provider: str
    capabilities: frozenset[str]
    version: str
    required_ram_mb: int
    required_vram_mb: int
    estimated_load_seconds: float
    supports_streaming: bool
    supports_vision: bool
    supports_embeddings: bool
    supports_tools: bool
    supports_coding: bool
    supports_reasoning: bool
    supports_json: bool
    keep_alive_seconds: float
    context_window: int
    temperature: float
    priority: int

    # Mutable runtime state
    state: ModelState = ModelState.UNLOADED
    last_used_at: datetime | None = None
    load_started_at: datetime | None = None
    load_completed_at: datetime | None = None
    load_duration_seconds: float = 0.0
    inference_count: int = 0
    error_count: int = 0
    last_error: str = ""

    def mark_loading(self) -> None:
        self.state = ModelState.LOADING
        self.load_started_at = datetime.now(timezone.utc)

    def mark_ready(self) -> None:
        self.state = ModelState.READY
        self.load_completed_at = datetime.now(timezone.utc)
        if self.load_started_at:
            delta = self.load_completed_at - self.load_started_at
            self.load_duration_seconds = delta.total_seconds()

    def mark_busy(self) -> None:
        self.state = ModelState.BUSY
        self.last_used_at = datetime.now(timezone.utc)
        self.inference_count += 1

    def mark_ready_from_busy(self) -> None:
        self.state = ModelState.READY
        self.last_used_at = datetime.now(timezone.utc)

    def mark_unloading(self) -> None:
        self.state = ModelState.UNLOADING

    def mark_unloaded(self) -> None:
        self.state = ModelState.UNLOADED
        self.load_started_at = None
        self.load_completed_at = None

    def mark_failed(self, error: str) -> None:
        self.state = ModelState.FAILED
        self.error_count += 1
        self.last_error = error

    @property
    def is_available(self) -> bool:
        return self.state == ModelState.READY

    @property
    def is_idle(self) -> bool:
        """True when READY and unused for longer than keep_alive_seconds."""
        if self.state != ModelState.READY or self.keep_alive_seconds <= 0:
            return False
        if self.last_used_at is None and self.load_completed_at is None:
            return True
        reference = self.last_used_at or self.load_completed_at
        if reference is None:
            return False
        idle_for = (datetime.now(timezone.utc) - reference).total_seconds()
        return idle_for > self.keep_alive_seconds


# ---------------------------------------------------------------------------
# Queue item (internal inference queue)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class InferenceQueueItem:
    """An inference request waiting in the execution queue."""

    request: CapabilityRequest
    model_name: str
    enqueued_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    future: Any = None  # asyncio.Future[InferenceResult]

    @property
    def wait_seconds(self) -> float:
        return (datetime.now(timezone.utc) - self.enqueued_at).total_seconds()


# ---------------------------------------------------------------------------
# Resource snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Point-in-time system resource metrics."""

    cpu_percent: float = 0.0
    ram_used_mb: float = 0.0
    ram_total_mb: float = 0.0
    ram_percent: float = 0.0
    gpu_vram_used_mb: float = 0.0
    gpu_vram_total_mb: float = 0.0
    gpu_vram_percent: float = 0.0
    gpu_utilization_percent: float = 0.0
    gpu_available: bool = False
    sampled_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# Telemetry record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InferenceTelemetryRecord:
    """Persisted record of one completed inference call."""

    request_id: UUID
    capability: str
    model_used: str
    provider_used: str
    status: InferenceStatus
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    was_fallback: bool
    error: str
    recorded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# Health check result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HealthCheckResult:
    """Result of a provider health check."""

    provider: str
    healthy: bool
    latency_ms: float = 0.0
    error: str = ""
    checked_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# Diagnostics snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RuntimeDiagnostics:
    """Complete runtime diagnostics snapshot."""

    loaded_models: tuple[str, ...]
    model_states: dict[str, str]
    active_requests: int
    queue_depth: int
    resources: ResourceSnapshot
    provider_health: dict[str, bool]
    total_inferences: int
    total_errors: int
    slow_inferences: int
    recent_load_times: dict[str, float]
    keep_alive_remaining: dict[str, float]
    sampled_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # Sprint B extensions
    current_complexity: str = "UNKNOWN"
    selected_strategy: str = "SINGLE"
    selected_model: str = "UNKNOWN"
    fallback_used: bool = False
    confidence: float = 1.0
    cache_hits: int = 0
    cache_misses: int = 0
    execution_time_ms: float = 0.0

    # Sprint C extensions (Universal Tool Execution Framework)
    registered_tools: tuple[str, ...] = ()
    loaded_tools: tuple[str, ...] = ()
    active_tool_executions: int = 0
    tool_queue_depth: int = 0
    running_tool_tasks: int = 0
    completed_tool_tasks: int = 0
    failed_tool_tasks: int = 0
    avg_tool_execution_time_ms: float = 0.0
    permission_requests: int = 0
    os_diagnostics: dict[str, Any] = field(default_factory=dict)
    ui_diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_lines(self) -> list[str]:
        """Format diagnostics as human-readable lines for the console."""
        lines = [
            "=" * 55,
            "   AION AI Runtime Diagnostics",
            "=" * 55,
            f"  Active Requests  : {self.active_requests}",
            f"  Queue Depth      : {self.queue_depth}",
            f"  Total Inferences : {self.total_inferences}",
            f"  Total Errors     : {self.total_errors}",
            f"  Slow Inferences  : {self.slow_inferences}",
            "",
            "  Adaptive Intelligence Layer:",
            f"    Complexity     : {self.current_complexity}",
            f"    Strategy       : {self.selected_strategy}",
            f"    Selected Model : {self.selected_model}",
            f"    Fallback Used  : {'yes' if self.fallback_used else 'no'}",
            f"    Confidence     : {self.confidence:.2f}",
            f"    Cache Hits     : {self.cache_hits}",
            f"    Cache Misses   : {self.cache_misses}",
            f"    Execution Time : {self.execution_time_ms:.1f}ms",
            "",
            "  Resources:",
            f"    CPU            : {self.resources.cpu_percent:.1f}%",
            f"    RAM            : {self.resources.ram_used_mb:.0f}/{self.resources.ram_total_mb:.0f} MB ({self.resources.ram_percent:.1f}%)",
        ]
        if self.resources.gpu_available:
            lines += [
                f"    GPU VRAM       : {self.resources.gpu_vram_used_mb:.0f}/{self.resources.gpu_vram_total_mb:.0f} MB ({self.resources.gpu_vram_percent:.1f}%)",
                f"    GPU Util       : {self.resources.gpu_utilization_percent:.1f}%",
            ]
        else:
            lines.append("    GPU            : not available")

        lines += [
            "",
            "  Universal Tool Execution Framework:",
            f"    Registered Tools  : {', '.join(self.registered_tools) if self.registered_tools else '(none)'}",
            f"    Loaded Tools      : {', '.join(self.loaded_tools) if self.loaded_tools else '(none)'}",
            f"    Active Executions : {self.active_tool_executions}",
            f"    Queue Depth       : {self.tool_queue_depth}",
            f"    Running Tasks     : {self.running_tool_tasks}",
            f"    Completed Tasks   : {self.completed_tool_tasks}",
            f"    Failed Tasks      : {self.failed_tool_tasks}",
            f"    Avg Execution Time: {self.avg_tool_execution_time_ms:.1f}ms",
            f"    Perm Requests     : {self.permission_requests}",
        ]

        if self.os_diagnostics:
            mouse_pos = self.os_diagnostics.get("mouse_position", {})
            focused = self.os_diagnostics.get("focused_state", {})
            running_apps = self.os_diagnostics.get("running_registered_applications", [])
            clipboard = self.os_diagnostics.get("clipboard_preview", "")
            safety = self.os_diagnostics.get("safety_mode", {})
            lines += [
                "",
                "  Operating System Control Layer (OSCL):",
                f"    Mouse Position    : ({mouse_pos.get('x', 0)}, {mouse_pos.get('y', 0)})",
                f"    Focused Window    : {focused.get('focused_window_title') or '(none)'} (HWND: {focused.get('focused_hwnd') or 0}, PID: {focused.get('focused_process_pid') or 0})",
                f"    Focused App       : {focused.get('focused_process_name') or '(none)'}",
                f"    Clipboard Preview : {repr(clipboard)}",
                f"    Running Apps      : {', '.join(running_apps) if running_apps else '(none)'}",
                f"    Safety Settings   : dry_run={safety.get('dry_run', False)}, simulation={safety.get('simulation', False)}",
            ]

        if self.ui_diagnostics:
            focused = self.ui_diagnostics.get("focused_window", {})
            detected = self.ui_diagnostics.get("detected_elements", [])
            last_click = self.ui_diagnostics.get("last_click")
            last_screenshot = self.ui_diagnostics.get("last_screenshot")
            ocr_status = self.ui_diagnostics.get("ocr_status")
            queue = self.ui_diagnostics.get("interaction_queue", {})
            lines += [
                "",
                "  UI Automation Layer:",
                f"    Focused Window    : {focused.get('title') or '(none)'} (HWND: {focused.get('hwnd') or 0}, PID: {focused.get('pid') or 0})",
                f"    Detected Elements : {len(detected)} button(s) detected",
                f"    Last Click Target : {last_click.get('element_name') if last_click else '(none)'}",
                f"    Last Screenshot   : {last_screenshot or '(none)'}",
                f"    OCR Status        : {ocr_status}",
                f"    Interaction Queue : {queue.get('history_length', 0)} actions logged",
            ]

        lines += ["", "  Loaded Models:"]
        if not self.loaded_models:
            lines.append("    (none)")
        for m in self.loaded_models:
            state = self.model_states.get(m, "unknown")
            load_t = self.recent_load_times.get(m, 0.0)
            ka = self.keep_alive_remaining.get(m, 0.0)
            lines.append(
                f"    {m:<30} state={state:<10} load={load_t:.1f}s  keep_alive={ka:.0f}s"
            )

        lines += ["", "  Provider Health:"]
        for p, ok in self.provider_health.items():
            lines.append(f"    {p:<20} {'healthy' if ok else 'unhealthy'}")

        lines.append("=" * 55)
        return lines
