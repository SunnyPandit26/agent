"""Unit tests for the AION AI Runtime Adaptive Intelligence Layer (Sprint B)."""

from __future__ import annotations

import asyncio
from uuid import uuid4
import pytest
from unittest.mock import AsyncMock, MagicMock

from aion.ai_runtime.models import (
    CapabilityRequest,
    InferenceResult,
    InferenceStatus,
    ModelState,
    ModelRecord,
    ResourceSnapshot,
)
from aion.ai_runtime.settings import AdaptiveSettings
from aion.ai_runtime.adaptive import (
    ComplexityAnalyzer,
    CapabilityAnalyzer,
    ModelCacheManager,
    ModelSelector,
    AdaptiveKeepAliveManager,
    ExecutionPlanner,
    ExecutionStrategyEngine,
    ConfidenceEvaluator,
    FallbackManager,
    ResponseMerger,
    AdaptiveInferenceManager,
)
from aion.ai_runtime.registry import ModelRegistry
from aion.ai_runtime.resource_manager import ResourceManager
from aion.ai_runtime.lifecycle import ModelLifecycleManager
from aion.ai_runtime.inference import InferenceManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model_record(
    name: str,
    provider: str = "mock",
    capabilities: set[str] | None = None,
    required_ram_mb: int = 0,
    required_vram_mb: int = 0,
    keep_alive_seconds: float = 300.0,
    priority: int = 0,
) -> ModelRecord:
    caps = capabilities or {"chat"}
    return ModelRecord(
        name=name,
        provider=provider,
        capabilities=frozenset(caps),
        version="latest",
        required_ram_mb=required_ram_mb,
        required_vram_mb=required_vram_mb,
        estimated_load_seconds=1.0,
        supports_streaming=True,
        supports_vision="vision" in caps,
        supports_embeddings="embeddings" in caps,
        supports_tools=False,
        supports_coding="coding" in caps,
        supports_reasoning="reasoning" in caps,
        supports_json=True,
        keep_alive_seconds=keep_alive_seconds,
        context_window=4096,
        temperature=0.2,
        priority=priority,
    )


# ---------------------------------------------------------------------------
# Sub-module Tests
# ---------------------------------------------------------------------------


def test_complexity_analyzer() -> None:
    analyzer = ComplexityAnalyzer()

    # Simple prompt -> LOW complexity
    req1 = CapabilityRequest(capability="chat", prompt="hello")
    res1 = analyzer.analyze(req1)
    assert res1["complexity_level"] == "LOW"

    # Mid complexity reasoning -> MEDIUM or HIGH
    req2 = CapabilityRequest(capability="chat", prompt="solve this math problem step-by-step")
    res2 = analyzer.analyze(req2)
    assert res2["complexity_level"] in ("MEDIUM", "HIGH")

    # Enterprise architecture refactoring -> HIGH or VERY HIGH
    req3 = CapabilityRequest(
        capability="chat",
        prompt="Refactor this concurrent enterprise microservice using asyncio, dynamic programming, and dynamic resource allocation for 10 million users",
    )
    res3 = analyzer.analyze(req3)
    assert res3["complexity_level"] in ("HIGH", "VERY HIGH")


def test_capability_analyzer() -> None:
    analyzer = CapabilityAnalyzer()

    # Default capability is chat
    req = CapabilityRequest(capability="chat", prompt="what is the capital of France?")
    caps = analyzer.analyze(req)
    assert "chat" in caps

    # Request containing vision cues
    req_v = CapabilityRequest(capability="chat", prompt="Analyze this png image framework")
    caps_v = analyzer.analyze(req_v)
    assert "vision" in caps_v

    # Request containing code cues
    req_c = CapabilityRequest(capability="chat", prompt="Write a python function to parse json")
    caps_c = analyzer.analyze(req_c)
    assert "coding" in caps_c


def test_model_cache_manager() -> None:
    async def run():
        registry = ModelRegistry()
        m1 = _make_model_record(name="model-1")
        m2 = _make_model_record(name="model-2")
        m3 = _make_model_record(name="model-3")
        m4 = _make_model_record(name="model-4")

        registry._records[m1.name] = m1
        registry._records[m2.name] = m2
        registry._records[m3.name] = m3
        registry._records[m4.name] = m4

        # Set READY so they can be evicted
        m1.state = ModelState.READY
        m2.state = ModelState.READY
        m3.state = ModelState.READY
        m4.state = ModelState.READY

        lifecycle = MagicMock(spec=ModelLifecycleManager)
        resources = MagicMock(spec=ResourceManager)
        resources.latest = ResourceSnapshot(
            cpu_percent=10.0,
            ram_percent=50.0,
            ram_used_mb=2048,
            ram_total_mb=8192,
            gpu_available=False,
            gpu_vram_percent=0.0,
            gpu_vram_used_mb=0,
            gpu_vram_total_mb=0,
            gpu_utilization_percent=0.0,
        )

        cache = ModelCacheManager(registry, lifecycle, resources, max_size=3)

        # Access models: cache fills up
        cache.record_access("model-1", was_ready=True)
        cache.record_access("model-2", was_ready=False)
        cache.record_access("model-3", was_ready=True)

        assert cache.hits == 2
        assert cache.misses == 1
        assert cache.cache_list == ["model-1", "model-2", "model-3"]

        # Access 4th model -> triggers eviction of oldest idle (model-1)
        cache.record_access("model-4", was_ready=False)
        assert "model-1" not in cache.cache_list
        lifecycle.request_unload.assert_called_once_with("model-1")

    asyncio.run(run())


def test_model_selector() -> None:
    registry = ModelRegistry()
    m1 = _make_model_record(name="m1", capabilities={"chat"}, required_ram_mb=1000, priority=1)
    m2 = _make_model_record(name="m2", capabilities={"chat", "coding"}, required_ram_mb=4000, priority=5)

    registry._records[m1.name] = m1
    registry._records[m2.name] = m2

    resources = MagicMock(spec=ResourceManager)
    selector = ModelSelector(registry, resources)
    cache = MagicMock(spec=ModelCacheManager)
    cache.cache_list = []

    # Chat capability -> selects smallest m1
    comp_low = {"normalized_score": 0.2, "expected_context": 512}
    sel1 = selector.select_model({"chat"}, comp_low, cache)
    assert sel1 == "m1"

    # Coding capability -> selects m2 because it supports coding
    sel2 = selector.select_model({"coding"}, comp_low, cache)
    assert sel2 == "m2"


def test_adaptive_keep_alive_manager() -> None:
    registry = ModelRegistry()
    m1 = _make_model_record(name="m1", capabilities={"chat"}, keep_alive_seconds=300.0)
    registry._records[m1.name] = m1

    resources = MagicMock(spec=ResourceManager)
    resources.latest = ResourceSnapshot(
        cpu_percent=10.0,
        ram_percent=30.0,
        ram_used_mb=1000,
        ram_total_mb=8000,
        gpu_available=False,
        gpu_vram_percent=0.0,
        gpu_vram_used_mb=0,
        gpu_vram_total_mb=0,
        gpu_utilization_percent=0.0,
    )

    settings = AdaptiveSettings(
        dynamic_keep_alive_enabled=True,
        min_keep_alive_seconds=60.0,
        max_keep_alive_seconds=600.0,
    )
    ka_manager = AdaptiveKeepAliveManager(registry, resources, settings)

    # 1. Record access
    ka_manager.record_access("m1")
    assert m1.keep_alive_seconds > 300.0

    # 2. Simulate memory pressure
    ka_manager._access_history["m1"] = []
    resources.latest = ResourceSnapshot(
        cpu_percent=10.0,
        ram_percent=90.0,
        ram_used_mb=7200,
        ram_total_mb=8000,
        gpu_available=False,
        gpu_vram_percent=0.0,
        gpu_vram_used_mb=0,
        gpu_vram_total_mb=0,
        gpu_utilization_percent=0.0,
    )
    ka_manager.update_keep_alive("m1")
    assert m1.keep_alive_seconds == 60.0


def test_execution_planner_and_strategy_engine() -> None:
    planner = ExecutionPlanner()

    # Simple chat prompt -> SINGLE strategy
    req = CapabilityRequest(capability="chat", prompt="hi")
    plan = planner.create_plan(req, {"chat"}, {"complexity_level": "LOW", "normalized_score": 0.1})
    assert plan.strategy == "SINGLE"
    assert len(plan.steps) == 1

    # Image prompt -> PIPELINE strategy
    req_img = CapabilityRequest(capability="chat", prompt="what is in this picture?")
    plan_img = planner.create_plan(req_img, {"chat", "vision"}, {"complexity_level": "MEDIUM", "normalized_score": 0.5})
    assert plan_img.strategy == "PIPELINE"
    assert plan_img.steps[0].capability == "vision"

    # Parallel prompts -> PARALLEL strategy
    req_par = CapabilityRequest(capability="chat", prompt="do this in parallel: solve X and write code")
    plan_par = planner.create_plan(req_par, {"coding", "reasoning"}, {"complexity_level": "HIGH", "normalized_score": 0.85})
    assert plan_par.strategy == "PARALLEL"

    # Resource checks fallback parallel to sequential
    resources = MagicMock(spec=ResourceManager)
    resources.latest = ResourceSnapshot(
        cpu_percent=95.0,
        ram_percent=50.0,
        ram_used_mb=2000,
        ram_total_mb=4000,
        gpu_available=False,
        gpu_vram_percent=0.0,
        gpu_vram_used_mb=0,
        gpu_vram_total_mb=0,
        gpu_utilization_percent=0.0,
    )
    engine = ExecutionStrategyEngine(resources, AdaptiveSettings())
    strat = engine.determine_strategy("PARALLEL")
    assert strat == "SEQUENTIAL"


def test_confidence_evaluator() -> None:
    evaluator = ConfidenceEvaluator()

    # Perfect output
    res_good = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        text="The capital of France is Paris.",
        capability="chat",
    )
    assert evaluator.evaluate(res_good) == 1.0

    # Uncertainty output
    res_uncertain = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        text="I don't know, but maybe it's not possible.",
        capability="chat",
    )
    assert evaluator.evaluate(res_uncertain) < 0.7

    # Placeholder output
    res_placeholder = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        text="[Placeholder response] details will go here.",
        capability="chat",
    )
    assert evaluator.evaluate(res_placeholder) < 0.5


def test_fallback_manager() -> None:
    registry = ModelRegistry()
    m1 = _make_model_record(name="m1", capabilities={"chat"}, priority=1)
    m2 = _make_model_record(name="m2", capabilities={"chat"}, priority=5)

    registry._records[m1.name] = m1
    registry._records[m2.name] = m2

    manager = FallbackManager(registry)
    fb = manager.get_fallback_model("m1", "chat")
    assert fb == "m2"


def test_response_merger() -> None:
    merger = ResponseMerger()

    res1 = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        text="<thinking>Let me think...</thinking>Step 1 logic.",
        capability="chat",
    )
    res2 = InferenceResult(
        request_id=uuid4(),
        status=InferenceStatus.SUCCESS,
        text="Step 2 final response.",
        capability="chat",
    )

    merged = merger.merge([res1, res2])
    assert "Let me think" not in merged
    assert "Step 1 logic." in merged
    assert "Step 2 final response." in merged


# ---------------------------------------------------------------------------
# Orchestrator Integration Tests
# ---------------------------------------------------------------------------


def test_adaptive_inference_orchestrator_success() -> None:
    async def run():
        base_manager = MagicMock(spec=InferenceManager)
        from aion.ai_runtime.settings import AIRuntimeSettings
        base_manager.settings = AIRuntimeSettings()
        base_manager.active_requests = 0

        registry = ModelRegistry()
        m1 = _make_model_record(name="m1")
        registry._records[m1.name] = m1

        lifecycle = AsyncMock(spec=ModelLifecycleManager)
        lifecycle.ensure_ready.return_value = True

        resources = MagicMock(spec=ResourceManager)
        resources.latest = ResourceSnapshot(
            cpu_percent=10.0,
            ram_percent=40.0,
            ram_used_mb=2000,
            ram_total_mb=8000,
            gpu_available=False,
            gpu_vram_percent=0.0,
            gpu_vram_used_mb=0,
            gpu_vram_total_mb=0,
            gpu_utilization_percent=0.0,
        )

        scheduler = MagicMock()
        scheduler.registry = registry
        scheduler.lifecycle = lifecycle
        scheduler.resources = resources
        scheduler.release = AsyncMock()

        provider = AsyncMock()
        provider.infer.return_value = InferenceResult(
            request_id=uuid4(),
            status=InferenceStatus.SUCCESS,
            text="Resolved chat response",
            model_used="m1",
            provider_used="mock",
            capability="chat",
        )

        provider_manager = MagicMock()
        provider_manager.get_or_raise.return_value = provider

        base_manager.scheduler = scheduler
        base_manager.provider_manager = provider_manager

        orchestrator = AdaptiveInferenceManager(
            base_inference_manager=base_manager,
            settings=AdaptiveSettings(),
        )

        request = CapabilityRequest(capability="chat", prompt="simple question")
        result = await orchestrator.infer(request)
        return result, orchestrator

    result, orchestrator = asyncio.run(run())
    assert result.status == InferenceStatus.SUCCESS
    assert result.text == "Resolved chat response"
    assert result.model_used == "m1"
    assert orchestrator.last_complexity == "LOW"
    assert orchestrator.last_strategy == "SINGLE"
    assert orchestrator.cache_manager.hits == 0
    assert orchestrator.cache_manager.misses == 1


def test_adaptive_orchestrator_low_confidence_triggers_fallback() -> None:
    async def run():
        base_manager = MagicMock(spec=InferenceManager)
        from aion.ai_runtime.settings import AIRuntimeSettings
        base_manager.settings = AIRuntimeSettings()
        base_manager.active_requests = 0

        registry = ModelRegistry()
        m1 = _make_model_record(name="m1", priority=1)
        m2 = _make_model_record(name="m2", priority=5)
        registry._records[m1.name] = m1
        registry._records[m2.name] = m2

        lifecycle = AsyncMock(spec=ModelLifecycleManager)
        lifecycle.ensure_ready.return_value = True

        resources = MagicMock(spec=ResourceManager)
        resources.latest = ResourceSnapshot(
            cpu_percent=10.0,
            ram_percent=40.0,
            ram_used_mb=2000,
            ram_total_mb=8000,
            gpu_available=False,
            gpu_vram_percent=0.0,
            gpu_vram_used_mb=0,
            gpu_vram_total_mb=0,
            gpu_utilization_percent=0.0,
        )

        scheduler = MagicMock()
        scheduler.registry = registry
        scheduler.lifecycle = lifecycle
        scheduler.resources = resources
        scheduler.release = AsyncMock()

        provider = AsyncMock()
        provider.infer.side_effect = [
            InferenceResult(
                request_id=uuid4(),
                status=InferenceStatus.SUCCESS,
                text="[Placeholder response] thinking details",
                model_used="m1",
                provider_used="mock",
                capability="chat",
            ),
            InferenceResult(
                request_id=uuid4(),
                status=InferenceStatus.SUCCESS,
                text="High confidence fallback response",
                model_used="m2",
                provider_used="mock",
                capability="chat",
            ),
        ]

        provider_manager = MagicMock()
        provider_manager.get_or_raise.return_value = provider

        base_manager.scheduler = scheduler
        base_manager.provider_manager = provider_manager

        orchestrator = AdaptiveInferenceManager(
            base_inference_manager=base_manager,
            settings=AdaptiveSettings(confidence_threshold=0.7),
        )

        request = CapabilityRequest(capability="chat", prompt="simple question")
        result = await orchestrator.infer(request)
        return result, orchestrator

    result, orchestrator = asyncio.run(run())
    assert result.status == InferenceStatus.SUCCESS
    assert result.text == "High confidence fallback response"
    assert result.model_used == "m2"
    assert orchestrator.last_fallback_used is True
