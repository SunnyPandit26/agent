"""AI Runtime Tests — Unit + Integration + Provider + Scheduler + Resource + Config."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from aion.ai_runtime.models import (
    CapabilityRequest,
    ModelCapability,
    ModelRecord,
    ModelState,
    InferenceStatus,
    ResourceSnapshot,
)
from aion.ai_runtime.registry import ModelRegistry
from aion.ai_runtime.settings import (
    AIRuntimeSettings,
    ModelDescriptorSettings,
    OllamaProviderSettings,
    SchedulerSettings,
    ResourceSettings,
    TelemetrySettings,
    load_ai_runtime_settings,
    dump_ai_runtime_settings,
)
from aion.ai_runtime.providers import MockAIProvider
from aion.ai_runtime.provider_manager import ProviderManager
from aion.ai_runtime.resource_manager import ResourceManager
from aion.ai_runtime.lifecycle import ModelLifecycleManager
from aion.ai_runtime.scheduler import ModelScheduler
from aion.ai_runtime.router import CapabilityRouter
from aion.ai_runtime.telemetry import TelemetryManager
from aion.ai_runtime.health import HealthMonitor
from aion.ai_runtime.inference import InferenceManager
from aion.ai_runtime.queue import ExecutionQueue, ExecutionQueueFullError
from aion.ai_runtime.manager import AIRuntime, build_runtime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _descriptor(name="test-model", provider="mock", caps=("chat",), **kw):
    return ModelDescriptorSettings(
        name=name, provider=provider,
        capabilities=caps,
        required_ram_mb=kw.get("required_ram_mb", 0),
        required_vram_mb=kw.get("required_vram_mb", 0),
        keep_alive_seconds=kw.get("keep_alive_seconds", 300.0),
        priority=kw.get("priority", 0),
    )


def _settings_with_model(name="m1", caps=("chat",)) -> AIRuntimeSettings:
    return AIRuntimeSettings(models=(_descriptor(name=name, caps=caps),))


def _registry_with_model(name="m1", caps=("chat",)) -> ModelRegistry:
    reg = ModelRegistry()
    reg.register_from_settings((_descriptor(name=name, caps=caps),))
    return reg


def _provider_manager_with_mock(response="ok") -> tuple[ProviderManager, MockAIProvider]:
    pm = ProviderManager()
    mock = MockAIProvider(response=response)
    pm.register(mock)
    return pm, mock


def _full_runtime(response="hello", caps=("chat",)) -> AIRuntime:
    settings = _settings_with_model(caps=caps)
    rt = build_runtime(settings)
    mock = MockAIProvider(response=response)
    rt.provider_manager.register(mock)
    return rt


# ---------------------------------------------------------------------------
# Config / Settings Tests
# ---------------------------------------------------------------------------

def test_default_ai_runtime_settings():
    s = AIRuntimeSettings()
    assert s.enabled is True
    assert s.fallback_to_rule_based is True
    assert len(s.models) == 0


def test_model_descriptor_fields():
    d = _descriptor(name="llama3", caps=("chat", "reasoning"))
    assert d.name == "llama3"
    assert "chat" in d.capabilities
    assert "reasoning" in d.capabilities


def test_load_ai_runtime_settings_from_dict():
    raw = {
        "enabled": True,
        "fallback_to_rule_based": False,
        "models": [
            {
                "name": "qwen:7b",
                "provider": "ollama",
                "capabilities": ["coding"],
                "required_ram_mb": 4096,
                "keep_alive_seconds": 120.0,
                "priority": 1,
            }
        ],
        "providers": {"ollama": {"base_url": "http://localhost:11434"}},
        "scheduler": {"max_concurrent_models": 3},
    }
    s = load_ai_runtime_settings(raw)
    assert s.fallback_to_rule_based is False
    assert len(s.models) == 1
    assert s.models[0].name == "qwen:7b"
    assert s.models[0].required_ram_mb == 4096
    assert s.scheduler.max_concurrent_models == 3


def test_dump_and_reload_roundtrip():
    original = AIRuntimeSettings(
        models=(_descriptor("llama3", caps=("chat",)),),
    )
    dumped = dump_ai_runtime_settings(original)
    reloaded = load_ai_runtime_settings(dumped)
    assert len(reloaded.models) == 1
    assert reloaded.models[0].name == "llama3"


def test_load_ai_runtime_settings_empty():
    s = load_ai_runtime_settings({})
    assert isinstance(s, AIRuntimeSettings)


def test_load_ai_runtime_settings_non_dict():
    s = load_ai_runtime_settings(None)
    assert isinstance(s, AIRuntimeSettings)


def test_config_in_runtime_settings():
    from aion.config.settings import RuntimeSettings
    rs = RuntimeSettings()
    assert isinstance(rs.ai_runtime, AIRuntimeSettings)


def test_config_save_load_roundtrip(tmp_path: Path):
    from aion.config.settings import RuntimeSettings, save_settings, load_settings
    s = RuntimeSettings()
    p = tmp_path / "settings.json"
    save_settings(s, p)
    loaded = load_settings(p)
    assert isinstance(loaded.ai_runtime, AIRuntimeSettings)


# ---------------------------------------------------------------------------
# Model Registry Tests
# ---------------------------------------------------------------------------

def test_registry_register_and_find():
    reg = _registry_with_model(name="m1", caps=("chat",))
    record = reg.find_best_for_capability("chat")
    assert record is not None
    assert record.name == "m1"


def test_registry_no_match_returns_none():
    reg = _registry_with_model(caps=("chat",))
    assert reg.find_best_for_capability("vision") is None


def test_registry_prefers_ready_model():
    reg = ModelRegistry()
    reg.register_from_settings((
        _descriptor("a", caps=("chat",), priority=0),
        _descriptor("b", caps=("chat",), priority=0),
    ))
    reg.get("a").mark_loading()
    reg.get("a").mark_ready()
    result = reg.find_best_for_capability("chat")
    assert result.name == "a"


def test_registry_skips_failed_model():
    reg = _registry_with_model()
    reg.get("m1").mark_failed("oops")
    assert reg.find_best_for_capability("chat") is None


def test_registry_loaded_and_ready():
    reg = _registry_with_model()
    assert len(reg.loaded()) == 0
    reg.get("m1").mark_loading()
    reg.get("m1").mark_ready()
    assert len(reg.loaded()) == 1
    assert len(reg.ready()) == 1


def test_registry_priority_ordering():
    reg = ModelRegistry()
    reg.register_from_settings((
        _descriptor("low", caps=("chat",), priority=0),
        _descriptor("high", caps=("chat",), priority=10),
    ))
    result = reg.find_best_for_capability("chat")
    assert result.name == "high"


# ---------------------------------------------------------------------------
# ModelRecord State Machine Tests
# ---------------------------------------------------------------------------

def test_model_record_state_transitions():
    r = ModelRecord(
        name="x", provider="mock",
        capabilities=frozenset({"chat"}), version="1",
        required_ram_mb=0, required_vram_mb=0,
        estimated_load_seconds=1.0, supports_streaming=True,
        supports_vision=False, supports_embeddings=False,
        supports_tools=False, supports_coding=False,
        supports_reasoning=False, supports_json=True,
        keep_alive_seconds=300.0, context_window=4096,
        temperature=0.2, priority=0,
    )
    assert r.state == ModelState.UNLOADED
    r.mark_loading()
    assert r.state == ModelState.LOADING
    r.mark_ready()
    assert r.state == ModelState.READY
    r.mark_busy()
    assert r.state == ModelState.BUSY
    r.mark_ready_from_busy()
    assert r.state == ModelState.READY
    r.mark_unloading()
    r.mark_unloaded()
    assert r.state == ModelState.UNLOADED


def test_model_record_idle_detection():
    from datetime import datetime, timezone, timedelta
    r = ModelRecord(
        name="x", provider="mock",
        capabilities=frozenset({"chat"}), version="1",
        required_ram_mb=0, required_vram_mb=0,
        estimated_load_seconds=1.0, supports_streaming=True,
        supports_vision=False, supports_embeddings=False,
        supports_tools=False, supports_coding=False,
        supports_reasoning=False, supports_json=True,
        keep_alive_seconds=10.0, context_window=4096,
        temperature=0.2, priority=0,
    )
    r.mark_loading()
    r.mark_ready()
    # Simulate old load time
    r.load_completed_at = datetime.now(timezone.utc) - timedelta(seconds=20)
    assert r.is_idle is True


# ---------------------------------------------------------------------------
# Provider Tests
# ---------------------------------------------------------------------------

def test_mock_provider_health_check():
    mock = MockAIProvider(healthy=True, latency_ms=3.0)
    healthy, latency = asyncio.run(mock.health_check())
    assert healthy is True
    assert latency == 3.0


def test_mock_provider_infer_success():
    mock = MockAIProvider(response="hello world")
    req = CapabilityRequest(capability="chat", prompt="hi")
    result = asyncio.run(mock.infer(req, model_name="test", temperature=0.2, timeout_seconds=10.0))
    assert result.succeeded
    assert result.text == "hello world"
    assert result.model_used == "test"


def test_mock_provider_infer_failure():
    mock = MockAIProvider(fail_inference=True)
    req = CapabilityRequest(capability="chat", prompt="hi")
    result = asyncio.run(mock.infer(req, model_name="x", temperature=0.2, timeout_seconds=10.0))
    assert result.status == InferenceStatus.FAILED


def test_mock_provider_stream():
    mock = MockAIProvider(response="one two three")
    req = CapabilityRequest(capability="chat", prompt="hi")
    async def collect():
        tokens = []
        async for t in mock.stream_infer(req, model_name="x", temperature=0.2, timeout_seconds=10.0):
            tokens.append(t)
        return tokens
    tokens = asyncio.run(collect())
    assert tokens == ["one", "two", "three"]


def test_mock_provider_load_and_unload():
    mock = MockAIProvider()
    asyncio.run(mock.load_model("m1"))
    asyncio.run(mock.unload_model("m1"))
    assert "m1" in mock.load_calls
    assert "m1" in mock.unload_calls


def test_unhealthy_mock_provider():
    mock = MockAIProvider(healthy=False)
    healthy, _ = asyncio.run(mock.health_check())
    assert healthy is False


# ---------------------------------------------------------------------------
# Provider Manager Tests
# ---------------------------------------------------------------------------

def test_provider_manager_register_and_get():
    pm, mock = _provider_manager_with_mock()
    assert pm.get("mock") is mock


def test_provider_manager_get_or_raise_missing():
    pm = ProviderManager()
    with pytest.raises(RuntimeError, match="not registered"):
        pm.get_or_raise("nonexistent")


def test_provider_manager_health_check():
    pm, _ = _provider_manager_with_mock()
    result = asyncio.run(pm.health_check("mock"))
    assert result.healthy is True


def test_provider_manager_health_check_all():
    pm, _ = _provider_manager_with_mock()
    results = asyncio.run(pm.health_check_all())
    assert "mock" in results
    assert results["mock"].healthy


def test_provider_manager_missing_health_check():
    pm = ProviderManager()
    result = asyncio.run(pm.health_check("missing"))
    assert result.healthy is False


# ---------------------------------------------------------------------------
# Resource Manager Tests
# ---------------------------------------------------------------------------

def test_resource_manager_can_load_no_limits():
    rm = ResourceManager(settings=ResourceSettings())
    assert rm.can_load_model(0, 0) is True


def test_resource_manager_sample_now():
    rm = ResourceManager(settings=ResourceSettings())
    snap = rm.sample_now()
    assert isinstance(snap, ResourceSnapshot)


def test_resource_manager_rejects_when_ram_full():
    rm = ResourceManager(settings=ResourceSettings(max_ram_usage_percent=0.0))
    # Inject a fake snapshot with 100% RAM
    from aion.ai_runtime.models import ResourceSnapshot
    rm._latest = ResourceSnapshot(ram_percent=100.0)
    assert rm.can_load_model(0, 0) is False


# ---------------------------------------------------------------------------
# Lifecycle Manager Tests
# ---------------------------------------------------------------------------

def test_lifecycle_ensure_ready_loads_model():
    reg = _registry_with_model()
    pm, mock = _provider_manager_with_mock()
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    success = asyncio.run(lc.ensure_ready("m1"))
    assert success is True
    assert reg.get("m1").state == ModelState.READY
    assert "m1" in mock.load_calls


def test_lifecycle_already_ready_is_noop():
    reg = _registry_with_model()
    pm, mock = _provider_manager_with_mock()
    reg.get("m1").mark_loading()
    reg.get("m1").mark_ready()
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    success = asyncio.run(lc.ensure_ready("m1"))
    assert success is True
    assert len(mock.load_calls) == 0  # no redundant load


def test_lifecycle_unload_model():
    reg = _registry_with_model()
    pm, mock = _provider_manager_with_mock()
    reg.get("m1").mark_loading()
    reg.get("m1").mark_ready()
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    success = asyncio.run(lc.request_unload("m1"))
    assert success is True
    assert reg.get("m1").state == ModelState.UNLOADED


def test_lifecycle_missing_model_returns_false():
    reg = ModelRegistry()
    pm, _ = _provider_manager_with_mock()
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    success = asyncio.run(lc.ensure_ready("nonexistent"))
    assert success is False


# ---------------------------------------------------------------------------
# Scheduler Tests
# ---------------------------------------------------------------------------

def test_scheduler_acquires_and_releases():
    reg = _registry_with_model()
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    record = asyncio.run(sched.acquire("chat"))
    assert record is not None
    assert record.state == ModelState.READY
    asyncio.run(sched.release(record.name))


def test_scheduler_returns_none_for_unknown_capability():
    reg = _registry_with_model(caps=("coding",))
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    result = asyncio.run(sched.acquire("vision"))
    assert result is None


def test_scheduler_max_concurrent_limit():
    """With max_concurrent=1 and no idle model, second acquire fails."""
    from aion.ai_runtime.settings import SchedulerSettings as SS
    from aion.ai_runtime.registry import ModelRegistry as MR

    reg = MR()
    reg.register_from_settings((
        _descriptor("a", caps=("chat",)),
        _descriptor("b", caps=("vision",)),
    ))
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    settings = SS(max_concurrent_models=1, idle_eviction_interval_seconds=999)
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=settings)
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=settings)

    # Acquire first model (chat)
    r1 = asyncio.run(sched.acquire("chat"))
    assert r1 is not None

    # Second model (vision) should fail — limit reached, no idle to evict
    r2 = asyncio.run(sched.acquire("vision"))
    assert r2 is None


# ---------------------------------------------------------------------------
# Capability Router Tests
# ---------------------------------------------------------------------------

def test_router_routes_to_ready_model():
    reg = _registry_with_model()
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    router = CapabilityRouter(scheduler=sched)
    record = asyncio.run(router.route("chat"))
    assert record is not None
    assert record.state == ModelState.READY


def test_router_returns_none_unknown_cap():
    reg = _registry_with_model(caps=("coding",))
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    router = CapabilityRouter(scheduler=sched)
    result = asyncio.run(router.route("vision"))
    assert result is None


# ---------------------------------------------------------------------------
# Telemetry Tests
# ---------------------------------------------------------------------------

def test_telemetry_records_success():
    from aion.ai_runtime.models import InferenceResult
    tm = TelemetryManager(settings=TelemetrySettings())
    result = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        text="ok", model_used="m", provider_used="p",
        capability="chat", duration_ms=50.0,
    )
    tm.record(result)
    assert tm.total_inferences == 1
    assert tm.total_errors == 0


def test_telemetry_counts_errors():
    from aion.ai_runtime.models import InferenceResult
    tm = TelemetryManager(settings=TelemetrySettings())
    result = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.FAILED,
        capability="chat", error="boom",
    )
    tm.record(result)
    assert tm.total_errors == 1


def test_telemetry_slow_inference_counted():
    from aion.ai_runtime.models import InferenceResult
    tm = TelemetryManager(settings=TelemetrySettings(slow_inference_threshold_seconds=0.001))
    result = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        capability="chat", duration_ms=100.0,
    )
    tm.record(result)
    assert tm.slow_inferences == 1


def test_telemetry_summary():
    from aion.ai_runtime.models import InferenceResult
    tm = TelemetryManager(settings=TelemetrySettings())
    for _ in range(3):
        tm.record(InferenceResult(request_id=uuid4(), status=InferenceStatus.SUCCESS, capability="chat", duration_ms=10.0))
    s = tm.summary()
    assert s["total_inferences"] == 3
    assert s["by_capability"]["chat"] == 3


def test_telemetry_disabled():
    from aion.ai_runtime.models import InferenceResult
    tm = TelemetryManager(settings=TelemetrySettings(enabled=False))
    tm.record(InferenceResult(request_id=uuid4(), status=InferenceStatus.SUCCESS, capability="chat"))
    assert tm.total_inferences == 0


# ---------------------------------------------------------------------------
# Inference Manager Tests
# ---------------------------------------------------------------------------

def _build_inference_manager(response="hello", fail=False):
    reg = _registry_with_model()
    pm, mock = _provider_manager_with_mock(response=response)
    if fail:
        mock._fail_inference = True
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    router = CapabilityRouter(scheduler=sched)
    tm = TelemetryManager(settings=TelemetrySettings())
    settings = AIRuntimeSettings(models=(_descriptor(),))
    return InferenceManager(
        router=router, scheduler=sched,
        provider_manager=pm, telemetry=tm, settings=settings,
    )


def test_inference_manager_success():
    im = _build_inference_manager(response="world")
    req = CapabilityRequest(capability="chat", prompt="hello")
    result = asyncio.run(im.infer(req))
    assert result.succeeded
    assert result.text == "world"


def test_inference_manager_fallback_when_no_model():
    reg = ModelRegistry()  # empty
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    router = CapabilityRouter(scheduler=sched)
    tm = TelemetryManager(settings=TelemetrySettings())
    settings = AIRuntimeSettings(fallback_to_rule_based=True)
    im = InferenceManager(router=router, scheduler=sched, provider_manager=pm, telemetry=tm, settings=settings)
    result = asyncio.run(im.infer(CapabilityRequest(capability="chat", prompt="test")))
    assert result.status == InferenceStatus.FALLBACK
    assert result.was_fallback is True


def test_inference_manager_model_unavailable_no_fallback():
    reg = ModelRegistry()
    pm, _ = _provider_manager_with_mock()
    rm = ResourceManager(settings=ResourceSettings())
    lc = ModelLifecycleManager(registry=reg, provider_manager=pm, settings=SchedulerSettings())
    sched = ModelScheduler(registry=reg, lifecycle=lc, resources=rm, settings=SchedulerSettings())
    router = CapabilityRouter(scheduler=sched)
    tm = TelemetryManager(settings=TelemetrySettings())
    settings = AIRuntimeSettings(fallback_to_rule_based=False)
    im = InferenceManager(router=router, scheduler=sched, provider_manager=pm, telemetry=tm, settings=settings)
    result = asyncio.run(im.infer(CapabilityRequest(capability="chat")))
    assert result.status == InferenceStatus.MODEL_UNAVAILABLE


# ---------------------------------------------------------------------------
# Execution Queue Tests
# ---------------------------------------------------------------------------

def test_execution_queue_processes_request():
    im = _build_inference_manager(response="queued result")
    queue = ExecutionQueue(settings=SchedulerSettings(), inference_fn=im.infer)
    req = CapabilityRequest(capability="chat", prompt="test")
    async def run():
        await queue.start()
        result = await queue.submit(req)
        await queue.stop()
        return result
    result = asyncio.run(run())
    assert result.succeeded
    assert result.text == "queued result"


def test_execution_queue_rejects_when_full():
    async def slow(req):
        await asyncio.sleep(10)
        from aion.ai_runtime.models import InferenceResult
        return InferenceResult(request_id=req.request_id, status=InferenceStatus.SUCCESS, capability=req.capability)

    queue = ExecutionQueue(settings=SchedulerSettings(max_queue_size=1), inference_fn=slow)
    async def run():
        await queue.start()
        req1 = CapabilityRequest(capability="chat", prompt="a")
        req2 = CapabilityRequest(capability="chat", prompt="b")
        req3 = CapabilityRequest(capability="chat", prompt="c")
        t1 = asyncio.create_task(queue.submit(req1))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(queue.submit(req2))
        await asyncio.sleep(0.05)
        with pytest.raises(ExecutionQueueFullError):
            await queue.submit(req3)
        t1.cancel()
        t2.cancel()
        await queue.stop()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# Full AIRuntime Integration Tests
# ---------------------------------------------------------------------------

def test_build_runtime_assembles_correctly():
    rt = _full_runtime()
    assert rt.registry is not None
    assert rt.provider_manager is not None
    assert rt.inference_manager is not None
    assert len(rt.provider_manager.names()) > 0


def test_runtime_infer_end_to_end():
    async def run():
        rt = _full_runtime(response="integration response")
        await rt.start()
        req = CapabilityRequest(capability="chat", prompt="hello")
        result = await rt.infer(req)
        await rt.stop()
        return result
    result = asyncio.run(run())
    assert result.succeeded
    assert result.text == "integration response"


def test_runtime_fallback_no_model():
    async def run():
        settings = AIRuntimeSettings(fallback_to_rule_based=True)
        rt = build_runtime(settings)
        rt.provider_manager.register(MockAIProvider())
        await rt.start()
        result = await rt.infer(CapabilityRequest(capability="chat", prompt="test"))
        await rt.stop()
        return result
    result = asyncio.run(run())
    assert result.status == InferenceStatus.FALLBACK


def test_runtime_diagnostics():
    async def run():
        rt = _full_runtime()
        await rt.start()
        diag = rt.diagnostics()
        await rt.stop()
        return diag
    diag = asyncio.run(run())
    assert isinstance(diag.model_states, dict)
    assert isinstance(diag.resources, ResourceSnapshot)


def test_runtime_diagnostics_as_lines():
    async def run():
        rt = _full_runtime()
        await rt.start()
        lines = rt.diagnostics().as_lines()
        await rt.stop()
        return lines
    lines = asyncio.run(run())
    assert any("AION" in l for l in lines)


def test_runtime_start_stop_idempotent():
    async def run():
        rt = _full_runtime()
        await rt.start()
        await rt.start()  # second start is a no-op
        await rt.stop()
        await rt.stop()   # second stop is a no-op
    asyncio.run(run())


def test_runtime_multiple_inferences():
    async def run():
        rt = _full_runtime(response="multi")
        await rt.start()
        results = await asyncio.gather(
            rt.infer(CapabilityRequest(capability="chat", prompt="a")),
            rt.infer(CapabilityRequest(capability="chat", prompt="b")),
        )
        await rt.stop()
        return results
    results = asyncio.run(run())
    assert all(r.succeeded for r in results)


# ---------------------------------------------------------------------------
# Health Monitor Tests
# ---------------------------------------------------------------------------

def test_health_monitor_reports_healthy():
    pm, _ = _provider_manager_with_mock()
    monitor = HealthMonitor(provider_manager=pm, check_interval_seconds=999)
    async def run():
        await monitor.start()
        result = monitor.is_healthy("mock")
        await monitor.stop()
        return result
    assert asyncio.run(run()) is True


def test_health_monitor_reports_unhealthy():
    pm = ProviderManager()
    pm.register(MockAIProvider(healthy=False))
    monitor = HealthMonitor(provider_manager=pm, check_interval_seconds=999)
    async def run():
        await monitor.start()
        result = monitor.is_healthy("mock")
        await monitor.stop()
        return result
    assert asyncio.run(run()) is False


# ---------------------------------------------------------------------------
# Brain isolation: Brain must NOT import ai_runtime internals
# ---------------------------------------------------------------------------

def test_brain_does_not_import_ai_runtime_providers():
    import importlib, sys
    # Brain modules must not import OllamaProvider or MockAIProvider
    brain_modules = [k for k in sys.modules if k.startswith("aion.brain")]
    for mod_name in brain_modules:
        mod = sys.modules[mod_name]
        src = getattr(mod, "__file__", "") or ""
        if src:
            content = Path(src).read_text(encoding="utf-8", errors="ignore")
            assert "OllamaProvider" not in content, f"{mod_name} must not reference OllamaProvider"
            assert "ollama" not in content.lower() or "# ollama" in content.lower(), \
                f"{mod_name} must not reference ollama (except in comments)"
