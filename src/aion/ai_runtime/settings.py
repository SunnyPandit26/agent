"""AI Runtime settings — everything configurable, no hardcoded values."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Model descriptor (one entry in model registry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelDescriptorSettings:
    """External configuration for one model.

    Loaded from ``ai_runtime.models`` in settings.json.
    Nothing here is hardcoded — all values come from configuration.
    """

    name: str
    """Unique model identifier (e.g. ``"llama3.2:3b"``)."""

    provider: str
    """Provider key (e.g. ``"ollama"``, ``"openai"``)."""

    capabilities: tuple[str, ...]
    """Capabilities this model provides (e.g. ``("chat", "reasoning")``)."""

    version: str = "latest"
    required_ram_mb: int = 0
    required_vram_mb: int = 0
    estimated_load_seconds: float = 10.0
    supports_streaming: bool = True
    supports_vision: bool = False
    supports_embeddings: bool = False
    supports_tools: bool = False
    supports_coding: bool = False
    supports_reasoning: bool = False
    supports_json: bool = True
    keep_alive_seconds: float = 300.0
    """How long to keep the model warm after last use (0 = unload immediately)."""

    context_window: int = 4096
    temperature: float = 0.2
    priority: int = 0
    """Higher priority models are preferred when multiple match a capability."""


# ---------------------------------------------------------------------------
# Provider settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OllamaProviderSettings:
    """Connection settings for the Ollama provider."""

    base_url: str = "http://localhost:11434"
    request_timeout_seconds: float = 120.0
    connect_timeout_seconds: float = 5.0
    max_retries: int = 3
    retry_delay_seconds: float = 1.0


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    """All configured provider connections."""

    ollama: OllamaProviderSettings = field(default_factory=OllamaProviderSettings)
    default_provider: str = "ollama"


# ---------------------------------------------------------------------------
# Scheduler settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SchedulerSettings:
    """Model scheduler policy configuration."""

    max_concurrent_models: int = 2
    """Maximum number of models loaded simultaneously."""

    max_queue_size: int = 32
    """Maximum pending inference requests before rejecting."""

    load_timeout_seconds: float = 60.0
    """Maximum time to wait for model to become READY."""

    idle_eviction_interval_seconds: float = 30.0
    """How often to scan for idle models to unload."""

    prefer_reuse: bool = True
    """Prefer reusing an already-loaded model over loading a new one."""


# ---------------------------------------------------------------------------
# Resource manager settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResourceSettings:
    """Resource monitoring thresholds."""

    max_ram_usage_percent: float = 85.0
    max_cpu_usage_percent: float = 90.0
    max_vram_usage_percent: float = 90.0
    poll_interval_seconds: float = 5.0
    """How often to sample system resource metrics."""


# ---------------------------------------------------------------------------
# Telemetry settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TelemetrySettings:
    """Runtime telemetry and diagnostics settings."""

    enabled: bool = True
    max_history_entries: int = 500
    """Maximum inference history entries retained in memory."""

    slow_inference_threshold_seconds: float = 10.0
    """Log a warning when inference exceeds this duration."""



# ---------------------------------------------------------------------------
# Adaptive intelligence settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdaptiveSettings:
    """Settings for the Adaptive Intelligence Layer."""

    enabled: bool = True
    confidence_threshold: float = 0.7
    max_fallback_retries: int = 2
    parallel_execution_allowed: bool = True
    min_ram_for_parallel_mb: int = 4096
    min_vram_for_parallel_mb: int = 2048
    max_cpu_for_parallel_percent: float = 75.0
    cache_max_size: int = 3
    dynamic_keep_alive_enabled: bool = True
    min_keep_alive_seconds: float = 60.0
    max_keep_alive_seconds: float = 1200.0


# ---------------------------------------------------------------------------
# Top-level AI Runtime settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AIRuntimeSettings:
    """Complete AI Runtime configuration block.

    Embedded inside ``RuntimeSettings`` under the key ``"ai_runtime"``.
    """

    enabled: bool = True
    models: tuple[ModelDescriptorSettings, ...] = field(default_factory=tuple)
    providers: ProviderSettings = field(default_factory=ProviderSettings)
    scheduler: SchedulerSettings = field(default_factory=SchedulerSettings)
    resources: ResourceSettings = field(default_factory=ResourceSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    adaptive: AdaptiveSettings = field(default_factory=AdaptiveSettings)
    fallback_to_rule_based: bool = True
    """Fall back to RuleBasedLLMProvider when no model is available."""


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def load_ai_runtime_settings(payload: object) -> AIRuntimeSettings:
    """Load ``AIRuntimeSettings`` from a raw JSON dict (may be empty/missing)."""

    if not isinstance(payload, dict):
        return AIRuntimeSettings()

    raw_models = payload.get("models", [])
    models: list[ModelDescriptorSettings] = []
    for m in raw_models if isinstance(raw_models, list) else []:
        if not isinstance(m, dict):
            continue
        caps = m.get("capabilities", [])
        models.append(
            ModelDescriptorSettings(
                name=str(m.get("name", "")),
                provider=str(m.get("provider", "ollama")),
                capabilities=tuple(str(c) for c in (caps if isinstance(caps, list) else [])),
                version=str(m.get("version", "latest")),
                required_ram_mb=int(m.get("required_ram_mb", 0)),
                required_vram_mb=int(m.get("required_vram_mb", 0)),
                estimated_load_seconds=float(m.get("estimated_load_seconds", 10.0)),
                supports_streaming=bool(m.get("supports_streaming", True)),
                supports_vision=bool(m.get("supports_vision", False)),
                supports_embeddings=bool(m.get("supports_embeddings", False)),
                supports_tools=bool(m.get("supports_tools", False)),
                supports_coding=bool(m.get("supports_coding", False)),
                supports_reasoning=bool(m.get("supports_reasoning", False)),
                supports_json=bool(m.get("supports_json", True)),
                keep_alive_seconds=float(m.get("keep_alive_seconds", 300.0)),
                context_window=int(m.get("context_window", 4096)),
                temperature=float(m.get("temperature", 0.2)),
                priority=int(m.get("priority", 0)),
            )
        )

    prov = payload.get("providers", {}) if isinstance(payload.get("providers"), dict) else {}
    olla = prov.get("ollama", {}) if isinstance(prov.get("ollama"), dict) else {}
    sched = payload.get("scheduler", {}) if isinstance(payload.get("scheduler"), dict) else {}
    res = payload.get("resources", {}) if isinstance(payload.get("resources"), dict) else {}
    tel = payload.get("telemetry", {}) if isinstance(payload.get("telemetry"), dict) else {}
    adap = payload.get("adaptive", {}) if isinstance(payload.get("adaptive"), dict) else {}

    return AIRuntimeSettings(
        enabled=bool(payload.get("enabled", True)),
        models=tuple(models),
        providers=ProviderSettings(
            ollama=OllamaProviderSettings(
                base_url=str(olla.get("base_url", "http://localhost:11434")),
                request_timeout_seconds=float(olla.get("request_timeout_seconds", 120.0)),
                connect_timeout_seconds=float(olla.get("connect_timeout_seconds", 5.0)),
                max_retries=int(olla.get("max_retries", 3)),
                retry_delay_seconds=float(olla.get("retry_delay_seconds", 1.0)),
            ),
            default_provider=str(prov.get("default_provider", "ollama")),
        ),
        scheduler=SchedulerSettings(
            max_concurrent_models=int(sched.get("max_concurrent_models", 2)),
            max_queue_size=int(sched.get("max_queue_size", 32)),
            load_timeout_seconds=float(sched.get("load_timeout_seconds", 60.0)),
            idle_eviction_interval_seconds=float(sched.get("idle_eviction_interval_seconds", 30.0)),
            prefer_reuse=bool(sched.get("prefer_reuse", True)),
        ),
        resources=ResourceSettings(
            max_ram_usage_percent=float(res.get("max_ram_usage_percent", 85.0)),
            max_cpu_usage_percent=float(res.get("max_cpu_usage_percent", 90.0)),
            max_vram_usage_percent=float(res.get("max_vram_usage_percent", 90.0)),
            poll_interval_seconds=float(res.get("poll_interval_seconds", 5.0)),
        ),
        telemetry=TelemetrySettings(
            enabled=bool(tel.get("enabled", True)),
            max_history_entries=int(tel.get("max_history_entries", 500)),
            slow_inference_threshold_seconds=float(tel.get("slow_inference_threshold_seconds", 10.0)),
        ),
        adaptive=AdaptiveSettings(
            enabled=bool(adap.get("enabled", True)),
            confidence_threshold=float(adap.get("confidence_threshold", 0.7)),
            max_fallback_retries=int(adap.get("max_fallback_retries", 2)),
            parallel_execution_allowed=bool(adap.get("parallel_execution_allowed", True)),
            min_ram_for_parallel_mb=int(adap.get("min_ram_for_parallel_mb", 4096)),
            min_vram_for_parallel_mb=int(adap.get("min_vram_for_parallel_mb", 2048)),
            max_cpu_for_parallel_percent=float(adap.get("max_cpu_for_parallel_percent", 75.0)),
            cache_max_size=int(adap.get("cache_max_size", 3)),
            dynamic_keep_alive_enabled=bool(adap.get("dynamic_keep_alive_enabled", True)),
            min_keep_alive_seconds=float(adap.get("min_keep_alive_seconds", 60.0)),
            max_keep_alive_seconds=float(adap.get("max_keep_alive_seconds", 1200.0)),
        ),
        fallback_to_rule_based=bool(payload.get("fallback_to_rule_based", True)),
    )


def dump_ai_runtime_settings(settings: AIRuntimeSettings) -> dict:
    """Serialise ``AIRuntimeSettings`` to a JSON-compatible dict."""

    return {
        "enabled": settings.enabled,
        "fallback_to_rule_based": settings.fallback_to_rule_based,
        "models": [
            {
                "name": m.name,
                "provider": m.provider,
                "capabilities": list(m.capabilities),
                "version": m.version,
                "required_ram_mb": m.required_ram_mb,
                "required_vram_mb": m.required_vram_mb,
                "estimated_load_seconds": m.estimated_load_seconds,
                "supports_streaming": m.supports_streaming,
                "supports_vision": m.supports_vision,
                "supports_embeddings": m.supports_embeddings,
                "supports_tools": m.supports_tools,
                "supports_coding": m.supports_coding,
                "supports_reasoning": m.supports_reasoning,
                "supports_json": m.supports_json,
                "keep_alive_seconds": m.keep_alive_seconds,
                "context_window": m.context_window,
                "temperature": m.temperature,
                "priority": m.priority,
            }
            for m in settings.models
        ],
        "providers": {
            "default_provider": settings.providers.default_provider,
            "ollama": {
                "base_url": settings.providers.ollama.base_url,
                "request_timeout_seconds": settings.providers.ollama.request_timeout_seconds,
                "connect_timeout_seconds": settings.providers.ollama.connect_timeout_seconds,
                "max_retries": settings.providers.ollama.max_retries,
                "retry_delay_seconds": settings.providers.ollama.retry_delay_seconds,
            },
        },
        "scheduler": {
            "max_concurrent_models": settings.scheduler.max_concurrent_models,
            "max_queue_size": settings.scheduler.max_queue_size,
            "load_timeout_seconds": settings.scheduler.load_timeout_seconds,
            "idle_eviction_interval_seconds": settings.scheduler.idle_eviction_interval_seconds,
            "prefer_reuse": settings.scheduler.prefer_reuse,
        },
        "resources": {
            "max_ram_usage_percent": settings.resources.max_ram_usage_percent,
            "max_cpu_usage_percent": settings.resources.max_cpu_usage_percent,
            "max_vram_usage_percent": settings.resources.max_vram_usage_percent,
            "poll_interval_seconds": settings.resources.poll_interval_seconds,
        },
        "telemetry": {
            "enabled": settings.telemetry.enabled,
            "max_history_entries": settings.telemetry.max_history_entries,
            "slow_inference_threshold_seconds": settings.telemetry.slow_inference_threshold_seconds,
        },
        "adaptive": {
            "enabled": settings.adaptive.enabled,
            "confidence_threshold": settings.adaptive.confidence_threshold,
            "max_fallback_retries": settings.adaptive.max_fallback_retries,
            "parallel_execution_allowed": settings.adaptive.parallel_execution_allowed,
            "min_ram_for_parallel_mb": settings.adaptive.min_ram_for_parallel_mb,
            "min_vram_for_parallel_mb": settings.adaptive.min_vram_for_parallel_mb,
            "max_cpu_for_parallel_percent": settings.adaptive.max_cpu_for_parallel_percent,
            "cache_max_size": settings.adaptive.cache_max_size,
            "dynamic_keep_alive_enabled": settings.adaptive.dynamic_keep_alive_enabled,
            "min_keep_alive_seconds": settings.adaptive.min_keep_alive_seconds,
            "max_keep_alive_seconds": settings.adaptive.max_keep_alive_seconds,
        },
    }
